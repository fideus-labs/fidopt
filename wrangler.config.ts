// What cf hands to wrangler, which bundles the Worker of cloudflare.config.ts: the folder of the files it serves
import { defineWranglerConfig } from "wrangler/experimental-config";

export default defineWranglerConfig({ assetsDirectory: "_build/site" });
