import { useCallback, useEffect, useState } from "react"
import { storageService } from "./api"
import { STORAGE_KEYS } from "./config"

export type ThemeMode = "light" | "dark"

function getSystemTheme(): ThemeMode {
  if (typeof window !== "undefined" && window.matchMedia("(prefers-color-scheme: dark)").matches) {
    return "dark"
  }
  return "light"
}

function applyThemeClass(theme: ThemeMode): void {
  if (typeof document === "undefined") return
  document.documentElement.classList.toggle("dark", theme === "dark")
}

export function useTheme() {
  const [theme, setThemeState] = useState<ThemeMode>(() => {
    try {
      const stored = localStorage.getItem(STORAGE_KEYS.THEME)
      if (stored) {
        const parsed = JSON.parse(stored)
        if (parsed === "light" || parsed === "dark") return parsed
      }
    } catch {
      // Ignore
    }
    return getSystemTheme()
  })

  useEffect(() => {
    applyThemeClass(theme)
  }, [theme])

  useEffect(() => {
    let active = true
    storageService.get<ThemeMode | null>(STORAGE_KEYS.THEME, null).then((saved) => {
      if (active && (saved === "light" || saved === "dark")) {
        setThemeState(saved)
        applyThemeClass(saved)
      }
    })
    return () => {
      active = false
    }
  }, [])

  const setTheme = useCallback((next: ThemeMode) => {
    setThemeState(next)
    applyThemeClass(next)
    void storageService.set(STORAGE_KEYS.THEME, next)
  }, [])

  const toggleTheme = useCallback(() => {
    setTheme(theme === "dark" ? "light" : "dark")
  }, [theme, setTheme])

  return { theme, setTheme, toggleTheme }
}
