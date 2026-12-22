import { StrictMode, type ReactNode } from "react";
import { createRoot } from "react-dom/client";

// the evaluation screen is a page of its own with its own look, so it loads none of the other screens or their styles
const page: Promise<ReactNode> = window.location.pathname.startsWith("/evals")
  ? import("./evals/Evals").then((m) => <m.Evals />)
  : import("./App").then((m) => <m.App />);

void page.then((node) =>
  createRoot(document.getElementById("root")!).render(<StrictMode>{node}</StrictMode>),
);
