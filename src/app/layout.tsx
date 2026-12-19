import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "Gemini Decision 2 Scoring & Routing Console",
  description:
    "Low-latency calibrated probability scoring, ticket classification, alert triage, and intent routing."
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
