FROM node:24-slim AS builder
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY index.html tsconfig.json vite.config.ts ./
COPY public ./public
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
COPY src/lib/bookReview.ts src/lib/writingFlow.ts src/lib/trainingProbe.ts src/lib/proseQuality.ts ./src/lib/
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv && \
    python3 -m venv /opt/edda-tokenizer && \
    /opt/edda-tokenizer/bin/pip install --no-cache-dir -r server/tokenizer-requirements.txt
ENV EDDA_TOKENIZER_PYTHON=/opt/edda-tokenizer/bin/python
COPY --from=builder /app/dist ./dist

VOLUME ["/app/data"]
EXPOSE 3880

CMD ["node", "server/index.mjs"]
