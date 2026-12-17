import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

const nodeRequire = createRequire(import.meta.url);
const pdfjsPackageRoot = path.dirname(nodeRequire.resolve('pdfjs-dist/package.json'));
const pdfjsAssetDirectories = [
  { name: 'cmaps', source: path.join(pdfjsPackageRoot, 'cmaps') },
  { name: 'standard_fonts', source: path.join(pdfjsPackageRoot, 'standard_fonts') },
  { name: 'wasm', source: path.join(pdfjsPackageRoot, 'wasm') },
  { name: 'iccs', source: path.join(pdfjsPackageRoot, 'iccs') },
] as const;

function pdfjsExternalAssets(): Plugin {
  return {
    name: 'pdfjs-external-assets',
    configureServer(server) {
      server.middlewares.use((request, response, next) => {
        const requestUrl = new URL(request.url ?? '/', 'http://localhost');
        const asset = pdfjsAssetDirectories.find(({ name }) => requestUrl.pathname.startsWith(`/pdfjs/${name}/`));
        if (!asset) {
          next();
          return;
        }

        let relativePath: string;
        try {
          relativePath = decodeURIComponent(requestUrl.pathname.replace(`/pdfjs/${asset.name}/`, '')).replace(/^\/+/, '');
        } catch {
          response.statusCode = 400;
          response.end('Invalid PDF.js asset path');
          return;
        }

        const sourcePath = path.resolve(asset.source, relativePath);
        const sourceRelative = path.relative(asset.source, sourcePath);
        if (sourceRelative.startsWith('..') || path.isAbsolute(sourceRelative)) {
          response.statusCode = 403;
          response.end('Forbidden');
          return;
        }
        if (!fs.existsSync(sourcePath) || !fs.statSync(sourcePath).isFile()) {
          response.statusCode = 404;
          response.end('Not found');
          return;
        }

        const contentType = sourcePath.endsWith('.wasm')
          ? 'application/wasm'
          : sourcePath.endsWith('.js')
            ? 'text/javascript'
            : 'application/octet-stream';
        response.setHeader('Content-Type', contentType);
        response.setHeader('Cache-Control', 'no-cache');
        fs.createReadStream(sourcePath).pipe(response);
      });
    },
    generateBundle() {
      for (const asset of pdfjsAssetDirectories) {
        for (const entry of fs.readdirSync(asset.source, { recursive: true })) {
          const relativePath = String(entry).replaceAll('\\', '/');
          const sourcePath = path.join(asset.source, relativePath);
          if (!fs.statSync(sourcePath).isFile()) continue;
          this.emitFile({
            type: 'asset',
            fileName: `pdfjs/${asset.name}/${relativePath}`,
            source: fs.readFileSync(sourcePath),
          });
        }
      }
    },
  };
}

export default defineConfig({
  plugins: [react(), pdfjsExternalAssets()],
  base: '/atlasrag/',


  build: { emptyOutDir: false },
  resolve: {
    alias: {



      'gl-bench': 'gl-bench/dist/gl-bench.module.js',
    },
  },
  server: {
    host: '0.0.0.0',
    port: 5173,
    proxy: {

      '/atlasrag/api': {
        target: 'http://127.0.0.1:8080',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/atlasrag\/api/, '/api'),
      },
      '/api': {
        target: 'http://127.0.0.1:8080',
        changeOrigin: true,
      },
    },
  },
});
