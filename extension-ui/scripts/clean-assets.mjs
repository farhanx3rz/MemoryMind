import { rmSync } from "node:fs"
import { resolve } from "node:path"

const assetsDir = resolve(import.meta.dirname, "../../extension/assets")
rmSync(assetsDir, { recursive: true, force: true })
