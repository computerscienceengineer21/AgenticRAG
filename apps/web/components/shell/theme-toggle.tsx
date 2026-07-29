"use client";

import { Moon, Sun } from "lucide-react";

import { useThemeStore } from "@/stores/theme-store";
import { cn } from "@/lib/utils";

export function ThemeToggle({ className }: { className?: string }) {
  const theme = useThemeStore((state) => state.theme);
  const toggleTheme = useThemeStore((state) => state.toggleTheme);
  const isDark = theme === "dark";

  return (
    <button
      type="button"
      role="switch"
      aria-checked={isDark}
      aria-label={isDark ? "Switch to light mode" : "Switch to dark mode"}
      onClick={toggleTheme}
      className={cn(
        "relative inline-flex h-8 w-[72px] shrink-0 cursor-pointer items-center rounded-full border border-border bg-muted p-0.5 transition-colors duration-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
        className,
      )}
    >
      {/* Track icons */}
      <Sun className="absolute left-2 h-3.5 w-3.5 text-muted-foreground/60" />
      <Moon className="absolute right-2 h-3.5 w-3.5 text-muted-foreground/60" />

      {/* Sliding thumb */}
      <span
        className={cn(
          "relative z-10 flex h-6 w-6 items-center justify-center rounded-full bg-card shadow-sm transition-transform duration-200",
          isDark ? "translate-x-[38px]" : "translate-x-0",
        )}
      >
        {isDark ? (
          <Moon className="h-3 w-3 text-foreground" />
        ) : (
          <Sun className="h-3 w-3 text-foreground" />
        )}
      </span>
    </button>
  );
}
