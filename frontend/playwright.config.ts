import {defineConfig} from "@playwright/test";
import {existsSync} from "node:fs";
const chrome="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
export default defineConfig({
  testDir:"./tests",timeout:120000,workers:1,fullyParallel:false,
  use:{baseURL:"http://127.0.0.1:3000",headless:true,
    launchOptions:existsSync(chrome)?{executablePath:chrome}:{}},
  reporter:[["list"]]
});
