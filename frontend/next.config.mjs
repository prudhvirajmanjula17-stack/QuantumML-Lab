import {fileURLToPath} from "node:url";
const config = {
  devIndicators: false,
  outputFileTracingRoot: fileURLToPath(new URL(".",import.meta.url))
};
export default config;
