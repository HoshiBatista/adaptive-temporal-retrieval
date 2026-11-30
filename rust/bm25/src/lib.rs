//! Bit-exact reimplementation of `rank_bm25.BM25Okapi` (0.2.2) scoring.
//!
//! Every floating-point operation follows the Python/numpy order so that scores are
//! identical bit for bit: IDF terms are summed in first-appearance order, and each
//! per-term contribution is `idf * ((tf * (k1 + 1)) / (tf + k1 * ((1 - b) + (b * dl) / avgdl)))`.
//! Documents without a query term receive exactly `+0.0` in Python, so the inverted index
//! may skip them without changing any score.

use std::collections::HashMap;

/// Pure-Rust index; the Python binding below is a thin wrapper.
pub struct Index {
    k1: f64,
    b: f64,
    avgdl: f64,
    doc_len: Vec<usize>,
    idf: HashMap<String, f64>,
    postings: HashMap<String, Vec<(u32, u32)>>,
    average_idf: f64,
}

impl Index {
    pub fn new(corpus: &[Vec<String>], k1: f64, b: f64, epsilon: f64) -> Result<Self, String> {
        if corpus.is_empty() {
            return Err("corpus must be nonempty".into());
        }
        if corpus.len() > u32::MAX as usize {
            return Err("corpus too large".into());
        }
        let mut doc_len = Vec::with_capacity(corpus.len());
        let mut postings: HashMap<String, Vec<(u32, u32)>> = HashMap::new();
        let mut nd: HashMap<String, usize> = HashMap::new();
        let mut nd_order: Vec<String> = Vec::new();
        let mut total_tokens: usize = 0;
        for (position, document) in corpus.iter().enumerate() {
            doc_len.push(document.len());
            total_tokens += document.len();
            let mut frequencies: HashMap<&str, u32> = HashMap::new();
            let mut first_seen: Vec<&str> = Vec::new();
            for word in document {
                let count = frequencies.entry(word.as_str()).or_insert(0);
                if *count == 0 {
                    first_seen.push(word.as_str());
                }
                *count += 1;
            }
            for word in first_seen {
                postings
                    .entry(word.to_owned())
                    .or_default()
                    .push((position as u32, frequencies[word]));
                match nd.get_mut(word) {
                    Some(count) => *count += 1,
                    None => {
                        nd.insert(word.to_owned(), 1);
                        nd_order.push(word.to_owned());
                    }
                }
            }
        }
        let n = corpus.len();
        let avgdl = total_tokens as f64 / n as f64;
        let mut idf = HashMap::with_capacity(nd.len());
        let mut idf_sum = 0.0_f64;
        let mut negative = Vec::new();
        for word in &nd_order {
            let freq = nd[word];
            let value = ((n - freq) as f64 + 0.5).ln() - (freq as f64 + 0.5).ln();
            idf.insert(word.clone(), value);
            idf_sum += value;
            if value < 0.0 {
                negative.push(word.clone());
            }
        }
        let average_idf = if nd_order.is_empty() {
            return Err("corpus must contain at least one token".into());
        } else {
            idf_sum / nd_order.len() as f64
        };
        let eps = epsilon * average_idf;
        for word in negative {
            idf.insert(word, eps);
        }
        Ok(Self {
            k1,
            b,
            avgdl,
            doc_len,
            idf,
            postings,
            average_idf,
        })
    }

    pub fn len(&self) -> usize {
        self.doc_len.len()
    }

    pub fn is_empty(&self) -> bool {
        self.doc_len.is_empty()
    }

    pub fn average_idf(&self) -> f64 {
        self.average_idf
    }

    pub fn scores(&self, query: &[String]) -> Vec<f64> {
        let mut score = vec![0.0_f64; self.doc_len.len()];
        let one_minus_b = 1.0 - self.b;
        let k1_plus_one = self.k1 + 1.0;
        for term in query {
            let Some(postings) = self.postings.get(term) else {
                continue; // `idf.get(q) or 0` multiplies zeros: no score changes.
            };
            let idf = self.idf[term];
            for &(position, tf) in postings {
                let tf = tf as f64;
                let dl = self.doc_len[position as usize] as f64;
                let denominator = tf + self.k1 * (one_minus_b + self.b * dl / self.avgdl);
                score[position as usize] += idf * (tf * k1_plus_one / denominator);
            }
        }
        score
    }

    /// Top-k positions by score descending, ties by position ascending (corpus order).
    pub fn top_k(&self, query: &[String], k: usize) -> Vec<(u32, f64)> {
        let scores = self.scores(query);
        let mut order: Vec<u32> = (0..scores.len() as u32).collect();
        let compare = |a: &u32, b: &u32| {
            scores[*b as usize]
                .partial_cmp(&scores[*a as usize])
                .expect("finite scores")
                .then(a.cmp(b))
        };
        let k = k.min(order.len());
        if k == 0 {
            return Vec::new();
        }
        if k < order.len() {
            order.select_nth_unstable_by(k - 1, compare);
            order.truncate(k);
        }
        order.sort_unstable_by(compare);
        order.into_iter().map(|i| (i, scores[i as usize])).collect()
    }
}

#[cfg(feature = "python")]
mod python {
    use super::Index;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyBytes;

    #[pyclass(frozen, name = "Bm25Okapi")]
    struct PyIndex {
        inner: Index,
    }

    #[pymethods]
    impl PyIndex {
        #[new]
        #[pyo3(signature = (corpus, k1=1.5, b=0.75, epsilon=0.25))]
        fn new(corpus: Vec<Vec<String>>, k1: f64, b: f64, epsilon: f64) -> PyResult<Self> {
            Index::new(&corpus, k1, b, epsilon)
                .map(|inner| Self { inner })
                .map_err(PyValueError::new_err)
        }

        fn __len__(&self) -> usize {
            self.inner.len()
        }

        #[getter]
        fn average_idf(&self) -> f64 {
            self.inner.average_idf()
        }

        /// Little-endian float64 bytes for all documents, in corpus order.
        fn scores<'py>(&self, py: Python<'py>, query: Vec<String>) -> Bound<'py, PyBytes> {
            let scores = py.detach(|| self.inner.scores(&query));
            let bytes: Vec<u8> = scores.iter().flat_map(|v| v.to_le_bytes()).collect();
            PyBytes::new(py, &bytes)
        }

        fn top_k(&self, py: Python<'_>, query: Vec<String>, k: usize) -> (Vec<u32>, Vec<f64>) {
            py.detach(|| self.inner.top_k(&query, k))
                .into_iter()
                .unzip()
        }
    }

    #[pymodule]
    fn temporalproof_bm25(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add_class::<PyIndex>()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::Index;

    fn corpus(docs: &[&str]) -> Vec<Vec<String>> {
        docs.iter()
            .map(|d| d.split_whitespace().map(str::to_owned).collect())
            .collect()
    }

    #[test]
    fn duplicate_query_terms_add_twice_and_unknown_terms_add_nothing() {
        let index = Index::new(
            &corpus(&["a b", "b c", "c d", "d e", "e f"]),
            1.5,
            0.75,
            0.25,
        )
        .unwrap();
        let once = index.scores(&["a".into()]);
        let twice = index.scores(&["a".into(), "a".into(), "zzz".into()]);
        assert_eq!(twice[0], once[0] + once[0]);
        assert_eq!(twice[1], 0.0);
    }

    #[test]
    fn top_k_breaks_ties_by_corpus_position() {
        let index = Index::new(&corpus(&["x", "y", "x", "z", "w"]), 1.5, 0.75, 0.25).unwrap();
        let top: Vec<u32> = index
            .top_k(&["x".into()], 3)
            .into_iter()
            .map(|h| h.0)
            .collect();
        assert_eq!(top, vec![0, 2, 1]);
    }

    #[test]
    fn empty_corpus_is_rejected() {
        assert!(Index::new(&[], 1.5, 0.75, 0.25).is_err());
        assert!(Index::new(&[vec![]], 1.5, 0.75, 0.25).is_err());
    }
}
