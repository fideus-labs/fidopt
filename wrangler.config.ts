// What cf hands to wrangler, which bundles the Workers of cloudflare.config.ts: the folder of the files each serves
import { defineWranglerConfig } from "wrangler/experimental-config";

export default defineWranglerConfig(({ mode }) => ({ assetsDirectory: mode === "docs" ? "_build/docs" : "_build/site" }));
