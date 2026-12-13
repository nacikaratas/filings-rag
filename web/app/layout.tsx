import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'filings-rag · cited answers over annual reports',
  description: 'Hybrid search (PostgreSQL full-text + pgvector, RRF in one SQL query), reranking and page-cited answers',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
