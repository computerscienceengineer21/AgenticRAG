import * as React from "react";

import { cn } from "@/lib/utils";

const Textarea = React.forwardRef<HTMLTextAreaElement, React.ComponentProps<"textarea">>(
  ({ className, ...props }, ref) => (
    <textarea
      ref={ref}
      // Same defect as Input: the second class string won the merge, so
      // `bg-secondary` applied — the brand orange in light mode.
      className={cn(
        "flex min-h-[96px] w-full rounded-xl border border-border bg-input px-4 py-3 text-[14px] leading-6 text-foreground shadow-none outline-none transition placeholder:text-muted-foreground/80 focus-visible:ring-2 focus-visible:ring-ring",
        className,
      )}
      {...props}
    />
  ),
);
Textarea.displayName = "Textarea";

export { Textarea };
