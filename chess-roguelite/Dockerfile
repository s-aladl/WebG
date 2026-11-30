# Production image for the CHESS game server (Online mode), for any container host.
# Build: docker build -t chess .      Run: docker run -p 8787:8787 -e PUBLIC_URL=https://chess.example.com -e TRUST_PROXY=1 chess

# 1. Build the browser app (type check + Vite bundle).
FROM node:24-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build

# 2. Runtime: production dependencies, the built app, and the server's TypeScript sources
#    (the rules engine and rooms run directly with Node's type stripping).
FROM node:24-alpine
ENV NODE_ENV=production HOST=0.0.0.0 PORT=8787
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --omit=dev && npm cache clean --force
COPY --from=build /app/dist ./dist
COPY src/game ./src/game
COPY src/online ./src/online
COPY src/session.ts ./src/session.ts
COPY server/online-server.mjs ./server/online-server.mjs
USER node
EXPOSE 8787
HEALTHCHECK --interval=30s --timeout=3s CMD wget -qO- "http://127.0.0.1:${PORT}/healthz" >/dev/null || exit 1
CMD ["node", "--experimental-strip-types", "--disable-warning=ExperimentalWarning", "server/online-server.mjs"]
