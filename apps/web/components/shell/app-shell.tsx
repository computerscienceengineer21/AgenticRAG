"use client";

import Link from "next/link";
import type { Route } from "next";
import { usePathname } from "next/navigation";
import {
	AreaChart,
	BookOpen,
	ScanSearch,
	SquareArrowOutUpRight,
	Sparkles,
} from "lucide-react";

import { ThemeToggle } from "@/components/shell/theme-toggle";
import { Badge } from "@/components/ui/badge";
import {
	tabListClass,
	tabTriggerActiveClass,
	tabTriggerClass,
} from "@/components/ui/tabs";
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
		label: "Playground",
		icon: ScanSearch,
		description: "Chat with your documents and inspect the full retrieval pipeline.",
	},
	{
		href: "/documents",
		label: "Documents",
		icon: BookOpen,
		description: "Track uploaded corpus items and their indexing state.",
	},
	{
		href: "/observability",
		label: "Observability",
		icon: AreaChart,
		description: "Monitor latency, success rates, and query traces.",
	},
] satisfies ReadonlyArray<{
	href: Route;
	label: string;
	icon: typeof ScanSearch;
	description: string;
}>;

export function AppShell({ children }: { children: React.ReactNode }) {
	const pathname = usePathname();
	const rightPanel = useLayoutStore((s) => s.rightPanel);

	const activeItem =
		navigation.find((item) => pathname.startsWith(item.href)) ?? navigation[0];

	return (
		<TooltipProvider delayDuration={300}>
			<div className="h-screen overflow-hidden bg-background">
				<div className="mx-auto flex h-full max-w-[1720px] flex-col gap-4 p-4 lg:gap-5 lg:p-5">
					<header className="surface-panel shrink-0 px-3 py-2.5 sm:px-4">
						<div className="flex items-center gap-3">
							{/* Brand */}
							<div className="flex shrink-0 items-center gap-2.5">
								<div className="flex h-8 w-8 items-center justify-center rounded-lg bg-primary text-primary-foreground shadow-sm">
									<Sparkles className="h-4 w-4 icon-sparkle" />
								</div>
								<div className="hidden sm:block">
									<p className="text-[13px] font-semibold leading-none text-foreground">
										Agentic RAG
									</p>
									<p className="mt-1 text-[11px] leading-none text-muted-foreground">
										AI Workbench
									</p>
								</div>
							</div>

							<div className="hidden h-8 w-px shrink-0 bg-border sm:block" />

							{/* Primary nav — icon-only below sm, icon + label from sm up */}
							<nav aria-label="Primary" className={cn(tabListClass, "shrink-0")}>
								{navigation.map((item) => {
									const Icon = item.icon;
									const active = pathname.startsWith(item.href);
									return (
										<Tooltip key={item.href}>
											<TooltipTrigger asChild>
												<Link
													href={item.href}
													aria-current={active ? "page" : undefined}
													className={cn(
														tabTriggerClass,
														active && tabTriggerActiveClass,
													)}
												>
													<Icon className="h-3.5 w-3.5" />
													<span className="hidden sm:inline">{item.label}</span>
												</Link>
											</TooltipTrigger>
											<TooltipContent side="bottom" className="text-[12px] sm:hidden">
												{item.label}
											</TooltipContent>
										</Tooltip>
									);
								})}
							</nav>

							{/* Active page description — only where there's room */}
							<p className="hidden min-w-0 flex-1 truncate text-[12px] text-muted-foreground xl:block">
								{activeItem.description}
							</p>

							{/* Status cluster */}
							<div className="ml-auto flex shrink-0 items-center gap-2 xl:ml-0">
								<Tooltip>
									<TooltipTrigger asChild>
										<Badge variant="live" className="hidden cursor-default gap-1 sm:inline-flex">
											<span className="h-1.5 w-1.5 rounded-full bg-success pulse-dot" />
											Live
										</Badge>
									</TooltipTrigger>
									<TooltipContent side="bottom" className="text-[12px]">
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
											className="flex h-8 w-8 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
										>
											<SquareArrowOutUpRight className="h-3.5 w-3.5" />
										</a>
									</TooltipTrigger>
									<TooltipContent side="bottom" className="text-[12px]">
										API Docs
									</TooltipContent>
								</Tooltip>
								<ThemeToggle />
							</div>
						</div>
					</header>

					{/* Content row — min-h-0 lets children's h-full / min-h-0 chains resolve */}
					<div className="flex min-h-0 flex-1 gap-4 lg:gap-5">
						<main className="flex min-w-0 flex-1 flex-col overflow-hidden">
							<div className="min-h-0 flex-1 overflow-y-auto">{children}</div>
						</main>

						{/* Right panel slot — registered by pages */}
						{rightPanel && (
							<div className="hidden w-[360px] shrink-0 lg:block">{rightPanel}</div>
						)}
					</div>
				</div>
			</div>
		</TooltipProvider>
	);
}
