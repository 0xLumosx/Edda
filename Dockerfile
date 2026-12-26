FROM node:24-slim AS builder
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY index.html tsconfig.json vite.config.ts ./
COPY src ./src
RUN npm run build

FROM node:24-slim AS runtime
WORKDIR /app
ENV NODE_ENV=production
ENV EDDA_HOST=0.0.0.0
ENV EDDA_PORT=3880
ENV EDDA_DATA_DIR=/app/data

COPY package.json package-lock.json ./
RUN npm ci --omit=dev
COPY server ./server
COPY --from=builder /app/dist ./dist

VOLUME ["/app/data"]
EXPOSE 3880

CMD ["node", "server/index.mjs"]
