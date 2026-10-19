import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { createBrowserRouter, Navigate, RouterProvider } from "react-router-dom";
// the prototype's stylesheets, in the prototype's order; tokens.css is the theme
import "./styles/tokens.css";
import "./styles/base.css";
import "./styles/components.css";
import "./styles/shell.css";
import "./styles/landing.css";
import "./styles/pages.css";
import "./styles/app.css";
import "./styles/workspace.css";
import "./styles/graph.css";
import "./styles/learn.css";
import "./styles/review.css";
import { Shell } from "./components/Shell";
import { AddCourse } from "./pages/AddCourse";
import { Compile } from "./pages/Compile";
import { CourseMap } from "./pages/CourseMap";

const router = createBrowserRouter([
  {
    element: <Shell />,
    children: [
      { path: "/", element: <Navigate to="/new" replace /> },
      { path: "/new", element: <AddCourse /> },
      { path: "/compile/:id", element: <Compile /> },
      { path: "/course/:id/map", element: <CourseMap /> },
      { path: "*", element: <Navigate to="/new" replace /> },
    ],
  },
]);

createRoot(document.getElementById("app")!).render(
  <StrictMode>
    <RouterProvider router={router} />
  </StrictMode>,
);
