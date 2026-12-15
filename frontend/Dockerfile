FROM node:22-bookworm-slim AS build

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm install --global npm@11.20.0 --no-audit --no-fund
RUN npm ci --no-audit --no-fund

COPY . .

ARG VITE_API_BASE=http://127.0.0.1:5000
ENV VITE_API_BASE=${VITE_API_BASE}

RUN npm run build

FROM build AS runtime-deps

WORKDIR /app

COPY runtime/package.json ./runtime-package.json
RUN cp runtime-package.json package.json \
    && rm -f package-lock.json \
    && npm prune --omit=dev --package-lock=false --no-audit --no-fund

FROM node:22-bookworm-slim AS runtime

WORKDIR /app

ENV NODE_ENV=production

COPY --from=runtime-deps /app/package.json ./package.json
COPY --from=runtime-deps /app/node_modules ./node_modules

COPY --from=build /app/dist/client ./dist/client
COPY --from=build /app/dist/server ./dist/server
COPY runtime-server.mjs ./

EXPOSE 5173

CMD ["node", "runtime-server.mjs"]
