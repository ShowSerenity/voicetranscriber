import { Link } from "wouter";

export default function NotFound() {
  return (
    <div className="flex flex-col items-center justify-center py-32 gap-4">
      <p className="text-5xl font-bold font-mono text-primary/30">404</p>
      <p className="text-sm text-muted-foreground">Страница не найдена</p>
      <Link href="/">
        <a className="text-sm text-primary hover:underline">← На главную</a>
      </Link>
    </div>
  );
}
