import type { Metadata } from "next";

import "@fontsource-variable/mulish/wght.css";
import "@fontsource-variable/inter-tight/wght.css";
import "@fontsource/jetbrains-mono/400.css";
import "@fontsource/jetbrains-mono/500.css";
import "@/app/globals.css";
import { AppProviders } from "@/providers/app-providers";

export const metadata: Metadata = {
  title: "Agentic RAG Console",
  description: "Developer console for ingestion, retrieval, and observability.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark" suppressHydrationWarning>
      <head>
        <script
          dangerouslySetInnerHTML={{
            __html: `(function(){try{var t=localStorage.getItem('agentic-rag-theme');if(t){var p=JSON.parse(t);var m=p&&p.state&&p.state.theme;if(m==='light'){document.documentElement.classList.remove('dark');}else{document.documentElement.classList.add('dark');}}}catch(e){document.documentElement.classList.add('dark');}})();`,
          }}
        />
      </head>
      <body suppressHydrationWarning>
        <AppProviders>{children}</AppProviders>
      </body>
    </html>
  );
}
