import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import { createServer } from "node:http";
import { extname, resolve, sep } from "node:path";
import { Readable } from "node:stream";
import { fileURLToPath } from "node:url";

import worker from "./dist/server/server.js";

const host = process.env.HOST ?? "0.0.0.0";
const port = Number(process.env.PORT ?? 5173);
const clientRoot = resolve(fileURLToPath(new URL("./dist/client/", import.meta.url)));
const contentTypes = new Map([
  [".css", "text/css; charset=utf-8"],
  [".html", "text/html; charset=utf-8"],
  [".ico", "image/x-icon"],
  [".jpeg", "image/jpeg"],
  [".jpg", "image/jpeg"],
  [".js", "text/javascript; charset=utf-8"],
  [".json", "application/json; charset=utf-8"],
  [".map", "application/json; charset=utf-8"],
  [".png", "image/png"],
  [".svg", "image/svg+xml"],
  [".ttf", "font/ttf"],
  [".webp", "image/webp"],
  [".woff", "font/woff"],
  [".woff2", "font/woff2"],
]);

function staticFilePath(pathname) {
  let decodedPath;
  try {
    decodedPath = decodeURIComponent(pathname);
  } catch {
    return null;
  }

  const filePath = resolve(clientRoot, `.${decodedPath}`);
  return filePath.startsWith(`${clientRoot}${sep}`) ? filePath : null;
}

async function serveStaticFile(request, response, pathname) {
  if (request.method !== "GET" && request.method !== "HEAD") return false;

  const filePath = staticFilePath(pathname);
  if (!filePath) return false;

  let fileInfo;
  try {
    fileInfo = await stat(filePath);
  } catch (error) {
    if (error?.code === "ENOENT" || error?.code === "ENOTDIR") return false;
    throw error;
  }
  if (!fileInfo.isFile()) return false;

  const immutable = pathname.startsWith("/assets/");
  response.writeHead(200, {
    "content-length": fileInfo.size,
    "content-type": contentTypes.get(extname(filePath)) ?? "application/octet-stream",
    "cache-control": immutable ? "public, max-age=31536000, immutable" : "no-cache",
  });
  if (request.method === "HEAD") {
    response.end();
  } else {
    createReadStream(filePath).pipe(response);
  }
  return true;
}

const server = createServer(async (incoming, outgoing) => {
  const requestUrl = new URL(
    incoming.url ?? "/",
    `http://${incoming.headers.host ?? `${host}:${port}`}`,
  );

  try {
    if (await serveStaticFile(incoming, outgoing, requestUrl.pathname)) return;

    const headers = new Headers();
    for (const [name, value] of Object.entries(incoming.headers)) {
      if (value !== undefined) {
        headers.set(name, Array.isArray(value) ? value.join(", ") : value);
      }
    }

    const method = incoming.method ?? "GET";
    const hasBody = method !== "GET" && method !== "HEAD";
    const request = new Request(requestUrl, {
      method,
      headers,
      ...(hasBody ? { body: Readable.toWeb(incoming), duplex: "half" } : {}),
    });
    const result = await worker.fetch(request, {}, {});

    outgoing.statusCode = result.status;
    result.headers.forEach((value, name) => outgoing.setHeader(name, value));
    if (method === "HEAD" || !result.body) {
      outgoing.end();
    } else {
      Readable.fromWeb(result.body).pipe(outgoing);
    }
  } catch (error) {
    console.error(error);
    if (!outgoing.headersSent) {
      outgoing.writeHead(500, { "content-type": "text/plain; charset=utf-8" });
    }
    outgoing.end("Internal server error");
  }
});

server.listen(port, host, () => {
  console.log(`Frontend listening on http://${host}:${port}`);
});
