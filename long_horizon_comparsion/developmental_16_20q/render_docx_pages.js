/* Fallback visual-QA renderer used when LibreOffice is unavailable.

Usage:
  node render_docx_pages.js <input.docx> <output-directory>
*/
const fs = require("fs");
const path = require("path");

const bundledNodeModules =
  "C:\\Users\\Owner\\.cache\\codex-runtimes\\codex-primary-runtime\\" +
  "dependencies\\node\\node_modules";
const rendererRoot =
  "C:\\MRDYH\\paper\\risk identification\\code\\document\\" +
  "codex first round\\qa_renderer";
const { chromium } = require(
  require.resolve("playwright", { paths: [bundledNodeModules] })
);

const input = process.argv[2];
const outDir = process.argv[3];
if (!input || !outDir) {
  throw new Error("Expected <input.docx> and <output-directory>");
}
if (!fs.existsSync(input)) {
  throw new Error(`DOCX not found: ${input}`);
}

(async () => {
  fs.mkdirSync(outDir, { recursive: true });
  for (const name of fs.readdirSync(outDir)) {
    if (/^page-\d+\.png$/i.test(name) || name === "render_summary.json") {
      fs.unlinkSync(path.join(outDir, name));
    }
  }
  const browser = await chromium.launch({
    headless: true,
    executablePath:
      "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1900, height: 2500 },
      deviceScaleFactor: 1,
    });
    await page.setContent(
      "<!doctype html><html><head><meta charset=\"utf-8\">" +
        "<style>body{margin:0;background:#6c7074}" +
        ".docx-wrapper{padding:24px!important}" +
        ".docx{box-shadow:0 2px 12px #303438}</style>" +
        "</head><body><div id=\"container\"></div></body></html>"
    );
    await page.addScriptTag({
      path: path.join(
        rendererRoot,
        "node_modules",
        ".pnpm",
        "jszip@3.10.1",
        "node_modules",
        "jszip",
        "dist",
        "jszip.min.js"
      ),
    });
    await page.addScriptTag({
      path: require.resolve("docx-preview", {
        paths: [path.join(rendererRoot, "node_modules")],
      }),
    });
    const bytes = [...fs.readFileSync(input)];
    await page.evaluate(async (data) => {
      const buffer = new Uint8Array(data).buffer;
      await docx.renderAsync(
        buffer,
        document.getElementById("container"),
        null,
        {
          className: "docx",
          inWrapper: true,
          ignoreWidth: false,
          ignoreHeight: false,
          ignoreFonts: false,
          breakPages: true,
          renderHeaders: true,
          renderFooters: true,
          renderFootnotes: true,
          renderEndnotes: true,
          useBase64URL: true,
        }
      );
    }, bytes);
    await page.waitForTimeout(1500);
    const pages = page.locator("section.docx");
    const count = await pages.count();
    if (!count) {
      throw new Error("No rendered pages");
    }
    for (let index = 0; index < count; index += 1) {
      await pages.nth(index).screenshot({
        path: path.join(
          outDir,
          `page-${String(index + 1).padStart(2, "0")}.png`
        ),
      });
    }
    fs.writeFileSync(
      path.join(outDir, "render_summary.json"),
      JSON.stringify(
        {
          document: input,
          renderer: "docx-preview fallback",
          pages: count,
        },
        null,
        2
      )
    );
    process.stdout.write(`${input}: ${count} pages\n`);
  } finally {
    await browser.close();
  }
})();

