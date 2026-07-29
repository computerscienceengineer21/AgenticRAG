import * as React from "react";

import { cn } from "@/lib/utils";

const Input = React.forwardRef<HTMLInputElement, React.ComponentProps<"input">>(
  ({ className, ...props }, ref) => (
    <input
      ref={ref}
      className={cn(
        "flex h-10 w-full rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2 text-sm text-foreground outline-none transition placeholder:text-muted-foreground focus-visible:ring-2 focus-visible:ring-ring",
        "h-11 rounded-xl border-white/[0.08] bg-secondary px-4 text-[14px] shadow-none placeholder:text-muted-foreground/80",
        className,
      )}
      {...props}
    />
  ),
);
Input.displayName = "Input";

export { Input };
