"use client";

import * as DialogPrimitive from "@radix-ui/react-dialog";
import { X } from "lucide-react";

import { cn } from "@/lib/utils";

export const Dialog = DialogPrimitive.Root;
export const DialogTrigger = DialogPrimitive.Trigger;

export function DialogContent({
  className,
  children,
  ...props
}: React.ComponentProps<typeof DialogPrimitive.Content>) {
  return (
    <DialogPrimitive.Portal>
      <DialogPrimitive.Overlay className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm" />
      {/* Themed tokens, not literals: `bg-[#111418]` and `border-white/[0.08]`
          kept the panel dark and its border invisible in light mode. `--popover`
          is rgb(14,16,20) in dark, so the dark appearance is unchanged. */}
      <DialogPrimitive.Content
        className={cn(
          "fixed left-1/2 top-1/2 z-50 w-[min(92vw,880px)] -translate-x-1/2 -translate-y-1/2 rounded-2xl border border-border bg-popover p-7 text-popover-foreground shadow-panel",
          className,
        )}
        {...props}
      >
        {children}
        {/* Icon-only, so it needs an explicit name to be announced as anything
            other than "button". */}
        <DialogPrimitive.Close
          aria-label="Close"
          className="absolute right-4 top-4 rounded-full p-2 text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </DialogPrimitive.Close>
      </DialogPrimitive.Content>
    </DialogPrimitive.Portal>
  );
}

export function DialogHeader({
  className,
  ...props
}: React.HTMLAttributes<HTMLDivElement>) {
  return <div className={cn("space-y-2", className)} {...props} />;
}

/**
 * Must wrap Radix's Title primitive, not a bare heading. Radix labels the dialog
 * with `aria-labelledby` pointing at the id this primitive generates, so a plain
 * `<h2>` leaves the dialog unnamed for screen readers — and Radix warns about it —
 * even when a heading is visibly rendered.
 */
export function DialogTitle({
  className,
  ...props
}: React.ComponentProps<typeof DialogPrimitive.Title>) {
  return (
    <DialogPrimitive.Title
      className={cn("text-xl font-semibold", className)}
      {...props}
    />
  );
}

/** Wraps Radix's Description primitive so it is announced via `aria-describedby`. */
export function DialogDescription({
  className,
  ...props
}: React.ComponentProps<typeof DialogPrimitive.Description>) {
  return (
    <DialogPrimitive.Description
      className={cn("text-sm text-muted-foreground", className)}
      {...props}
    />
  );
}
