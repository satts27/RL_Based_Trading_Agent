# TanStack Start (Lovable/Cloudflare) is not a static SPA, so this image
# builds with Vite then serves via `vite preview` instead of nginx.

FROM node:22-bookworm-slim AS build

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY . .

# Browser calls this URL. Default is host-published API, not Docker DNS
# (the browser cannot resolve http://api:5000).
ARG VITE_API_BASE=http://localhost:5000
ENV VITE_API_BASE=$VITE_API_BASE

RUN npm run build

FROM node:22-bookworm-slim

WORKDIR /app

COPY --from=build /app /app

ENV VITE_API_BASE=http://localhost:5000

EXPOSE 3000

CMD ["npx", "vite", "preview", "--host", "0.0.0.0", "--port", "3000"]
