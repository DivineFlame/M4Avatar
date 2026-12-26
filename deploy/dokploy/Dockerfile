FROM nginx:1.31-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
HEALTHCHECK --interval=10s CMD wget -q -O /dev/null http://127.0.0.1/avatar/healthz
