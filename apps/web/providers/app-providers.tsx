"use client";

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useState } from "react";
import { Toaster } from "sonner";

import { ThemeProvider } from "@/providers/theme-provider";
import { useThemeStore } from "@/stores/theme-store";

function SonnerToaster() {
  const theme = useThemeStore((s) => s.theme);
  return (
    <Toaster
      theme={theme}
      position="bottom-right"
      toastOptions={{
        classNames: {
          toast:
            "!bg-card !border-border !text-foreground !shadow-lg !rounded-xl !text-[13px]",
          title: "!font-semibold",
          description: "!text-muted-foreground",
          actionButton: "!bg-primary !text-primary-foreground",
          cancelButton: "!bg-muted !text-muted-foreground",
          closeButton: "!bg-muted !border-border !text-muted-foreground",
          success: "!text-success",
          error: "!text-destructive",
          warning: "!text-warning",
          info: "!text-foreground",
        },
      }}
      richColors
      closeButton
    />
  );
}

export function AppProviders({ children }: { children: React.ReactNode }) {
  const [queryClient] = useState(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: {
            retry: 1,
            staleTime: 15_000,
            refetchOnWindowFocus: false,
          },
          mutations: {
            retry: 0,
          },
        },
      }),
  );

  return (
    <QueryClientProvider client={queryClient}>
      <ThemeProvider>
        {children}
        <SonnerToaster />
      </ThemeProvider>
    </QueryClientProvider>
  );
}
