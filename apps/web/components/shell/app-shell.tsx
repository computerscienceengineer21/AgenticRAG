"use client";

import { useState } from "react";
import Link from "next/link";
import type { Route } from "next";
import { usePathname } from "next/navigation";
import {
	AreaChart,
	BookOpen,
	PanelLeft,
	PanelLeftClose,
	PanelLeftOpen,
	ScanSearch,
	SquareArrowOutUpRight,
	Sparkles,
	X,
} from "lucide-react";

import { ThemeToggle } from "@/components/shell/theme-toggle";
import { Badge } from "@/components/ui/badge";
import {
	Tooltip,
	TooltipContent,
	TooltipProvider,
	TooltipTrigger,
} from "@/components/ui/tooltip";
import { useLayoutStore } from "@/stores/layout-store";
import { cn } from "@/lib/utils";

const navigation = [
	{
		href: "/playground",
		label: "Query Playground",
		icon: ScanSearch,
		description: "Run & inspect queries",
	},
	{
		href: "/documents",
		label: "Documents",
		icon: BookOpen,
		description: "Manage your corpus",
	},
	{
		href: "/observability",
		label: "Observability",
		icon: AreaChart,
		description: "Traces & metrics",
	},
] satisfies ReadonlyArray<{
	href: Route;
	label: string;
	icon: typeof ScanSearch;
	description: string;
}>;

const PAGE_LABELS: Record<string, { title: string; description: string }> = {
	"/playground": {
		title: "Query Playground",
		description:
			"Chat with your documents and inspect the full retrieval pipeline.",
	},
	"/documents": {
		title: "Documents",
		description: "Track uploaded corpus items and their indexing state.",
	},
	"/observability": {
		title: "Observability",
		description: "Monitor latency, success rates, and query traces.",
	},
};

export function AppShell({ children }: { children: React.ReactNode }) {
	const pathname = usePathname();
	const [collapsed, setCollapsed] = useState(false);
	const [mobileOpen, setMobileOpen] = useState(false);

	const activePage =
		Object.entries(PAGE_LABELS).find(([key]) =>
			pathname.startsWith(key),
		)?.[1] ?? PAGE_LABELS["/playground"];

	const rightPanel = useLayoutStore((s) => s.rightPanel);

	/* ─── shared nav list ─────────────────────────────────────────── */
	const navItems = (mobile: boolean) =>
		navigation.map((item) => {
			const Icon = item.icon;
			const active = pathname.startsWith(item.href);
			const slim = !mobile && collapsed;
			const link = (
				<Link
					key={item.href}
					href={item.href}
					onClick={() => setMobileOpen(false)}
					className={cn(
						"group relative flex items-center gap-3 rounded-lg py-2.5 text-sm transition-all duration-150",
						slim ? "justify-center px-0" : "px-3",
						active
							? "bg-primary/10 text-foreground"
							: "text-muted-foreground hover:bg-muted hover:text-foreground",
					)}
				>
					{active && (
						<span className="absolute left-0 top-1/2 h-5 w-0.5 -translate-y-1/2 rounded-r-full bg-primary" />
					)}
					<span
						className={cn(
							"flex h-7 w-7 shrink-0 items-center justify-center rounded-md transition-colors",
							active
								? "bg-primary/15 text-primary"
								: "text-muted-foreground group-hover:text-foreground",
						)}
					>
						<Icon className="h-3.5 w-3.5" />
					</span>
					{!slim && (
						<div className="min-w-0 flex-1">
							<p className="truncate text-[13px] font-medium leading-none">
								{item.label}
							</p>
							<p className="mt-1 truncate text-[11px] text-muted-foreground/70">
								{item.description}
							</p>
						</div>
					)}
				</Link>
			);
			if (slim) {
				return (
					<Tooltip key={item.href}>
						<TooltipTrigger asChild>{link}</TooltipTrigger>
						<TooltipContent side="right" className="text-[12px]">
							{item.label}
						</TooltipContent>
					</Tooltip>
				);
			}
			return link;
		});

	/* ─── shared footer ───────────────────────────────────────────── */
	const footer = (mobile: boolean) => {
		const slim = !mobile && collapsed;
		return (
			<div
				className={cn(
					"border-t border-border",
					slim ? "p-2 flex flex-col items-center gap-2" : "p-3",
				)}
			>
				{slim ? (
					/* ── Collapsed footer: status dot + API docs icon ── */
					<>
						<Tooltip>
							<TooltipTrigger asChild>
								<div className="flex h-7 w-7 cursor-default items-center justify-center rounded-md">
									<span className="h-2 w-2 rounded-full bg-success pulse-dot" />
								</div>
							</TooltipTrigger>
							<TooltipContent side="right" className="text-[12px]">
								<p className="font-medium">System online</p>
								<p className="text-muted-foreground">FastAPI backend active</p>
							</TooltipContent>
						</Tooltip>
						<Tooltip>
							<TooltipTrigger asChild>
								<a
									href="http://127.0.0.1:8000/docs"
									target="_blank"
									rel="noreferrer"
									className="flex h-7 w-7 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
								>
									<SquareArrowOutUpRight className="h-3.5 w-3.5" />
								</a>
							</TooltipTrigger>
							<TooltipContent side="right" className="text-[12px]">
								API Docs
							</TooltipContent>
						</Tooltip>
					</>
				) : (
					/* ── Expanded footer ── */
					<div className="rounded-lg border border-primary/15 bg-primary/8 px-3 py-2.5">
						<div className="flex items-center justify-between gap-2">
							<div>
								<div className="flex items-center gap-2">
									<span className="h-1.5 w-1.5 rounded-full bg-success pulse-dot" />
									<span className="text-[11px] font-medium text-primary">
										System online
									</span>
								</div>
								<p className="mt-0.5 text-[11px] text-muted-foreground">
									FastAPI backend active
								</p>
							</div>
							<Tooltip>
								<TooltipTrigger asChild>
									<a
										href="http://127.0.0.1:8000/docs"
										target="_blank"
										rel="noreferrer"
										className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
									>
										<SquareArrowOutUpRight className="h-3.5 w-3.5" />
									</a>
								</TooltipTrigger>
								<TooltipContent side="top" className="text-[12px]">
									API Docs
								</TooltipContent>
							</Tooltip>
						</div>
					</div>
				)}
			</div>
		);
	};

	return (
		<TooltipProvider delayDuration={300}>
			<div className="min-h-screen bg-background">
				{/* Mobile overlay */}
				{mobileOpen && (
					<div
						className="fixed inset-0 z-40 bg-background/80 backdrop-blur-sm lg:hidden"
						onClick={() => setMobileOpen(false)}
					/>
				)}

				{/* Mobile drawer */}
				<aside
					className={cn(
						"fixed inset-y-0 left-0 z-50 w-[260px] surface-panel rounded-none border-r transition-transform duration-200 lg:hidden",
						mobileOpen ? "translate-x-0" : "-translate-x-full",
					)}
				>
					<div className="flex h-full flex-col">
						<div className="flex items-center gap-3 border-b border-border p-4">
							<div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-primary text-primary-foreground shadow-sm">
								<Sparkles className="h-4 w-4 icon-sparkle" />
							</div>
							<div className="min-w-0 flex-1">
								<p className="truncate text-[13px] font-semibold leading-none text-foreground">
									Agentic RAG
								</p>
								<p className="mt-1 truncate text-[11px] text-muted-foreground">
									AI Workbench
								</p>
							</div>
							<button
								type="button"
								onClick={() => setMobileOpen(false)}
								className="flex h-7 w-7 items-center justify-center rounded-md text-muted-foreground hover:bg-muted"
							>
								<X className="h-4 w-4" />
							</button>
						</div>
						<nav className="flex-1 space-y-0.5 p-3">
							<p className="mb-2 px-2 text-[10px] font-semibold uppercase tracking-widest text-muted-foreground/60">
								Navigation
							</p>
							{navItems(true)}
						</nav>
						{footer(true)}
					</div>
				</aside>

				{/* Page shell */}
				<div className="mx-auto flex max-w-[1720px] items-start gap-4 p-4 lg:gap-5 lg:p-5">
					{/* Desktop sidebar */}
					<aside
						className={cn(
							"surface-panel sticky top-5 hidden shrink-0 flex-col overflow-hidden lg:flex",
							"transition-[width] duration-200 ease-in-out",
							collapsed ? "w-[68px]" : "w-[232px]",
						)}
						style={{ height: "calc(100vh - 40px)" }}
					>
						<div className="flex h-full flex-col">
							{/* Logo / collapse row */}
							<div className="relative border-b border-border">
								{collapsed ? (
									/* ── Collapsed: icon + expand button below it ── */
									<div className="flex flex-col items-center gap-1.5 py-3">
										<div className="flex h-8 w-8 items-center justify-center rounded-lg bg-primary text-primary-foreground shadow-sm">
											<Sparkles className="h-4 w-4 icon-sparkle" />
										</div>
										<Tooltip>
											<TooltipTrigger asChild>
												<button
													type="button"
													onClick={() => setCollapsed(false)}
													aria-label="Expand sidebar"
													className="flex h-5 w-10 items-center justify-center rounded-md text-muted-foreground/50 transition-colors hover:bg-muted hover:text-foreground"
												>
													<PanelLeftOpen className="h-3.5 w-3.5" />
												</button>
											</TooltipTrigger>
											<TooltipContent side="right" className="text-[12px]">
												Expand sidebar
											</TooltipContent>
										</Tooltip>
									</div>
								) : (
									/* ── Expanded: full branding row ── */
									<div className="flex items-center gap-3 p-4">
										<div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-primary text-primary-foreground shadow-sm">
											<Sparkles className="h-4 w-4 icon-sparkle" />
										</div>
										<div className="min-w-0 flex-1">
											<p className="truncate text-[13px] font-semibold leading-none text-foreground">
												Agentic RAG
											</p>
											<p className="mt-1 truncate text-[11px] text-muted-foreground">
												AI Workbench
											</p>
										</div>
										<button
											type="button"
											onClick={() => setCollapsed(true)}
											aria-label="Collapse sidebar"
											className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
										>
											<PanelLeftClose className="h-3.5 w-3.5" />
										</button>
									</div>
								)}
							</div>

							{/* Nav */}
							<nav className="flex-1 space-y-0.5 p-3">
								{!collapsed && (
									<p className="mb-2 px-2 text-[10px] font-semibold uppercase tracking-widest text-muted-foreground/60">
										Navigation
									</p>
								)}
								{navItems(false)}
							</nav>

							{/* Footer */}
							{footer(false)}
						</div>
					</aside>

					{/* Main column — same sticky anchor as sidebar */}
					<main
						className="sticky top-5 flex min-w-0 flex-1 flex-col gap-4"
						style={{ height: "calc(100vh - 40px)" }}
					>
						<header className="surface-panel shrink-0 px-4 py-[14px] sm:px-5">
							<div className="flex items-center gap-3">
								<button
									type="button"
									className="flex h-8 w-8 items-center justify-center rounded-lg border border-border bg-muted text-muted-foreground transition-colors hover:text-foreground lg:hidden"
									onClick={() => setMobileOpen(true)}
									aria-label="Open menu"
								>
									<PanelLeft className="h-4 w-4" />
								</button>

								<div className="min-w-0 flex-1">
									<div className="flex items-center gap-2">
										<span className="hidden font-mono text-[10px] font-medium uppercase tracking-widest text-primary/70 sm:inline">
											AI Workbench
										</span>
										<span className="hidden text-border sm:inline">·</span>
										<Badge variant="live" className="gap-1">
											<span className="h-1.5 w-1.5 rounded-full bg-success pulse-dot" />
											Live
										</Badge>
									</div>
									<h1 className="mt-0.5 text-[18px] font-semibold leading-tight tracking-tight text-foreground sm:text-[20px]">
										{activePage.title}
									</h1>
								</div>

								<div className="flex shrink-0 items-center gap-3">
									<p className="hidden max-w-[300px] truncate text-[12px] text-muted-foreground xl:block">
										{activePage.description}
									</p>
									<ThemeToggle />
								</div>
							</div>
						</header>

						<div className="min-h-0 flex-1 overflow-y-auto">{children}</div>
					</main>

					{/* Right panel slot — same sticky anchor as sidebar, registered by pages */}
					{rightPanel && (
						<div
							className="sticky top-5 hidden shrink-0 lg:block"
							style={{ width: 360, height: "calc(100vh - 40px)" }}
						>
							{rightPanel}
						</div>
					)}
				</div>
			</div>
		</TooltipProvider>
	);
}
