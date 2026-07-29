import { cva, type VariantProps } from "class-variance-authority";
import * as React from "react";

import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-medium tracking-[0.02em] transition-colors",
  {
    variants: {
      variant: {
        default:
          "border-primary/20 bg-primary/10 text-primary dark:border-primary/30 dark:bg-primary/15",
        muted:
          "border-border bg-muted text-muted-foreground",
        secondary: "",
        success:
          "border-success/25 bg-success/10 text-success dark:border-success/30 dark:bg-success/15",
        warning:
          "border-warning/25 bg-warning/10 text-warning dark:border-warning/30 dark:bg-warning/15",
        destructive:
          "border-destructive/25 bg-destructive/10 text-destructive dark:border-destructive/30 dark:bg-destructive/15",
        live:
          "border-success/25 bg-success/8 text-success dark:border-success/25 dark:bg-success/10",
        outline:
          "border-border bg-transparent text-foreground",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  },
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLDivElement>,
    VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return (
    <div className={cn(badgeVariants({ variant }), className)} {...props} />
  );
}
