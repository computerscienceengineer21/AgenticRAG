import * as React from "react";

import { cn } from "@/lib/utils";

const Input = React.forwardRef<HTMLInputElement, React.ComponentProps<"input">>(
  ({ className, ...props }, ref) => (
    <input
      ref={ref}
      // Was two class strings whose later one won the tailwind-merge, leaving
      // `bg-secondary` in force — a neutral in dark mode but the brand orange in
      // light mode, so the field rendered orange. Collapsed to one themed string.
      className={cn(
        "flex h-11 w-full rounded-xl border border-border bg-input px-4 py-2 text-[14px] text-foreground shadow-none outline-none transition placeholder:text-muted-foreground/80 focus-visible:ring-2 focus-visible:ring-ring",
        className,
      )}
      {...props}
    />
  ),
);
Input.displayName = "Input";

export { Input };
