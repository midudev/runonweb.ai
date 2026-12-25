import { defineConfig } from "cf/config";

export default defineConfig({
	worker: {
		name: "runonweb",
		workersDev: false,
		previewUrls: false,
		compatibilityDate: "2026-09-11",
		observability: {
			enabled: true,
		},
		assets: {
			htmlHandling: "drop-trailing-slash",
			notFoundHandling: "404-page",
		},
		domains: [
			"runonweb.ai",
		],
	},
});
