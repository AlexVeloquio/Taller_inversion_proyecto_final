import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "./estilos.css";

const nodo = document.getElementById("raiz");
if (!nodo) throw new Error("Falta el nodo #raiz en index.html");

createRoot(nodo).render(
  <StrictMode>
    <App />
  </StrictMode>
);
