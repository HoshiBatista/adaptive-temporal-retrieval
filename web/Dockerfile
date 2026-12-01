# syntax=docker/dockerfile:1.7
# Static build served by unprivileged nginx, which also proxies /api to the API service.

FROM node:22-alpine AS build
WORKDIR /web
COPY package.json package-lock.json* ./
# `npm ci` once package-lock.json is committed; plain install only for the first build.
RUN --mount=type=cache,target=/root/.npm \
    if [ -f package-lock.json ]; then npm ci; else npm install --no-audit --no-fund; fi
COPY . .
RUN npm run build

FROM nginxinc/nginx-unprivileged:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /web/dist /usr/share/nginx/html
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=3s CMD wget -qO- http://127.0.0.1:8080/healthz || exit 1
