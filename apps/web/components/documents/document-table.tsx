"use client";

import { useMemo, useState } from "react";
import {
	CircleCheckBig,
	ChevronDown,
	ChevronUp,
	ChevronsUpDown,
	Timer,
	DatabaseZap,
	Eye,
	FileText,
	Loader2,
	RotateCcw,
	Search,
	Trash2,
	CircleX,
} from "lucide-react";
import { toast } from "sonner";

import { formatBytes, formatDateTime, formatNumber } from "@/lib/format";
import { removeDocumentFromBackend } from "@/lib/document-removal";
import type { DocumentStatus, UploadableDocument } from "@/lib/types";
import { useConsoleStore } from "@/stores/console-store";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
	Dialog,
	DialogContent,
	DialogDescription,
	DialogHeader,
	DialogTitle,
} from "@/components/ui/dialog";
import { Progress } from "@/components/ui/progress";
import { cn } from "@/lib/utils";
import {
	Tooltip,
	TooltipContent,
	TooltipTrigger,
} from "@/components/ui/tooltip";

/* ── Status helpers ────────────────────────────────────────────── */

const statusMeta: Record<
	DocumentStatus,
	{
		label: string;
		variant: "success" | "warning" | "destructive" | "muted";
		icon: React.ReactNode;
	}
> = {
	queued: {
		label: "Queued",
		variant: "muted",
		icon: <Timer className="h-3 w-3" />,
	},
	uploading: {
		label: "Uploading",
		variant: "warning",
		icon: <Loader2 className="h-3 w-3 animate-spin" />,
	},
	processing: {
		label: "Processing",
		variant: "warning",
		icon: <Loader2 className="h-3 w-3 animate-spin" />,
	},
	indexed: {
		label: "Indexed",
		variant: "success",
		icon: <CircleCheckBig className="h-3 w-3" />,
	},
	failed: {
		label: "Failed",
		variant: "destructive",
		icon: <CircleX className="h-3 w-3" />,
	},
};

/* ── Sort ──────────────────────────────────────────────────────── */

type SortKey = "name" | "size" | "status" | "uploadedAt" | "chunksCreated";
type SortDir = "asc" | "desc";

function SortIcon({ active, dir }: { active: boolean; dir: SortDir }) {
	if (!active) return <ChevronsUpDown className="h-3 w-3 opacity-40" />;
	return dir === "asc" ? (
		<ChevronUp className="h-3 w-3" />
	) : (
		<ChevronDown className="h-3 w-3" />
	);
}

/* ── File-type chip ────────────────────────────────────────────── */

function FileTypeChip({ type }: { type: string }) {
	const ext = type.split("/").pop()?.toUpperCase().slice(0, 4) ?? "FILE";
	return (
		<Badge className="rounded-full bg-blue-100 px-1.5 py-0.5 text-[10px] text-blue-500 dark:bg-blue-500/10 dark:text-blue-400 border border-blue-500/10 dark:border-blue-500/20">
			{ext}
		</Badge>
	);
}

/* ── Main component ────────────────────────────────────────────── */

export function DocumentTable() {
	const documents = useConsoleStore((s) => s.documents);
	const deleteDocument = useConsoleStore((s) => s.deleteDocument);
	const updateDocument = useConsoleStore((s) => s.updateDocument);

	const [search, setSearch] = useState("");
	const [sortKey, setSortKey] = useState<SortKey>("uploadedAt");
	const [sortDir, setSortDir] = useState<SortDir>("desc");
	const [previewDoc, setPreviewDoc] = useState<UploadableDocument | null>(null);
	const [deleteId, setDeleteId] = useState<string | null>(null);
	const [isDeleting, setIsDeleting] = useState(false);

	const handleSort = (key: SortKey) => {
		if (key === sortKey) setSortDir((d) => (d === "asc" ? "desc" : "asc"));
		else {
			setSortKey(key);
			setSortDir("asc");
		}
	};

	const filtered = useMemo(() => {
		const q = search.toLowerCase();
		return documents
			.filter((d) => d.name.toLowerCase().includes(q) || d.status.includes(q))
			.sort((a, b) => {
				let aVal: string | number = 0;
				let bVal: string | number = 0;
				if (sortKey === "name") {
					aVal = a.name;
					bVal = b.name;
				} else if (sortKey === "size") {
					aVal = a.size;
					bVal = b.size;
				} else if (sortKey === "status") {
					aVal = a.status;
					bVal = b.status;
				} else if (sortKey === "uploadedAt") {
					aVal = a.uploadedAt;
					bVal = b.uploadedAt;
				} else if (sortKey === "chunksCreated") {
					aVal = a.chunksCreated ?? 0;
					bVal = b.chunksCreated ?? 0;
				}
				if (aVal < bVal) return sortDir === "asc" ? -1 : 1;
				if (aVal > bVal) return sortDir === "asc" ? 1 : -1;
				return 0;
			});
	}, [documents, search, sortKey, sortDir]);

	const confirmDelete = async () => {
		if (!deleteId || isDeleting) return;
		const doc = documents.find((d) => d.id === deleteId);
		if (!doc) {
			setDeleteId(null);
			return;
		}

		setIsDeleting(true);
		try {
			await removeDocumentFromBackend(doc);
			deleteDocument(deleteId);
			setDeleteId(null);
			toast.success("Document removed", {
				description: doc.name,
			});
		} catch (error) {
			const message =
				error instanceof Error ? error.message : "Failed to remove document";
			toast.error("Could not remove document", { description: message });
		} finally {
			setIsDeleting(false);
		}
	};

	const handleReindex = (doc: UploadableDocument) => {
		updateDocument(doc.id, { status: "processing", progress: 60 });
		toast.info("Re-indexing started", { description: doc.name });
		setTimeout(() => {
			updateDocument(doc.id, { status: "indexed", progress: 100 });
			toast.success("Re-indexed successfully", { description: doc.name });
		}, 2500);
	};

	const cols: { key: SortKey; label: string; sortable: boolean }[] = [
		{ key: "name", label: "Document", sortable: true },
		{ key: "status", label: "Status", sortable: true },
		{ key: "uploadedAt", label: "Uploaded", sortable: true },
		{ key: "size", label: "Size", sortable: true },
		{ key: "chunksCreated", label: "Chunks", sortable: true },
	];

	return (
		<>
			{/* Search + stats bar */}
			<div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
				<div className="relative max-w-xs w-full">
					<Search className="absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted-foreground" />
					<input
						value={search}
						onChange={(e) => setSearch(e.target.value)}
						placeholder="Search documents…"
						className="h-9 w-full rounded-lg border border-border bg-muted/40 pl-9 pr-3 text-[13px] text-foreground placeholder:text-muted-foreground focus:border-primary/40 focus:outline-none focus:ring-0"
					/>
				</div>
				<div className="flex items-center gap-3 text-[12px] text-muted-foreground">
					<span>
						{filtered.length} of {documents.length} documents
					</span>
					<span>·</span>
					<span>
						{documents.filter((d) => d.status === "indexed").length} indexed
					</span>
					{documents.filter((d) => d.status === "failed").length > 0 && (
						<>
							<span>·</span>
							<span className="text-destructive">
								{documents.filter((d) => d.status === "failed").length} failed
							</span>
						</>
					)}
				</div>
			</div>

			{/* Table */}
			<div className="surface-panel overflow-hidden">
				<div className="overflow-x-auto">
					<table className="w-full min-w-[640px] text-left">
						<thead className="border-b border-border">
							<tr>
								{cols.map((col) => (
									<th
										key={col.key}
										className={cn(
											"px-4 py-3 text-[11px] font-semibold uppercase tracking-widest text-muted-foreground",
											col.sortable &&
												"cursor-pointer select-none hover:text-foreground",
										)}
										onClick={() => col.sortable && handleSort(col.key)}
									>
										<div className="flex items-center gap-1.5">
											{col.label}
											{col.sortable && (
												<SortIcon active={sortKey === col.key} dir={sortDir} />
											)}
										</div>
									</th>
								))}
								<th className="px-4 py-3 text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">
									Actions
								</th>
							</tr>
						</thead>
						<tbody>
							{filtered.length ? (
								filtered.map((doc, i) => {
									const meta = statusMeta[doc.status];
									const isActive =
										doc.status === "uploading" || doc.status === "processing";
									return (
										<tr
											key={doc.id}
											className={cn(
												"group border-b border-border transition-colors last:border-0",
												"hover:bg-muted/30",
											)}
										>
											{/* Document name */}
											<td className="px-4 py-3.5">
												<div className="flex items-start gap-3">
													<div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-primary/20 bg-primary/10">
														<FileText className="h-3.5 w-3.5 text-primary" />
													</div>
													<div className="min-w-0">
														<p className="truncate max-w-[200px] text-[13px] font-medium text-foreground">
															{doc.name}
														</p>
														<div className="mt-1 flex items-center gap-2">
															<span className="font-mono text-[11px] text-muted-foreground">
																{(doc.backendDocumentId ?? doc.id).slice(0, 8)}…
															</span>
															<FileTypeChip type={doc.type} />
														</div>
													</div>
												</div>
											</td>

											{/* Status */}
											<td className="px-4 py-3.5">
												<div className="space-y-1.5">
													<Badge variant={meta.variant} className="gap-1">
														{meta.icon}
														{meta.label}
													</Badge>
													{isActive && (
														<Progress
															value={doc.progress}
															className="h-1 w-24"
														/>
													)}
												</div>
											</td>

											{/* Uploaded */}
											<td className="px-4 py-3.5 text-[12px] text-muted-foreground">
												{formatDateTime(doc.uploadedAt)}
											</td>

											{/* Size */}
											<td className="px-4 py-3.5 text-[12px] text-muted-foreground">
												{formatBytes(doc.size)}
											</td>

											{/* Chunks */}
											<td className="px-4 py-3.5">
												{doc.chunksCreated != null ? (
													<div>
														<span className="text-[13px] font-medium text-foreground">
															{formatNumber(doc.chunksCreated)}
														</span>
														{doc.embeddingsGenerated != null && (
															<p className="text-[11px] text-muted-foreground">
																{formatNumber(doc.embeddingsGenerated)}{" "}
																embeddings
															</p>
														)}
													</div>
												) : (
													<span className="text-[12px] text-muted-foreground">
														—
													</span>
												)}
											</td>

											{/* Actions */}
											<td className="px-4 py-3.5">
												<div className="flex items-center gap-1">
													<Tooltip>
														<TooltipTrigger asChild>
															<Button
																size="icon"
																variant="ghost"
																className="h-7 w-7"
																onClick={() => {
																	setPreviewDoc(doc);
																}}
															>
																<Eye className="h-3.5 w-3.5" />
															</Button>
														</TooltipTrigger>
														<TooltipContent
															side="bottom"
															className="text-[10px]"
														>
															View Metadata
														</TooltipContent>
													</Tooltip>

													<Tooltip>
														<TooltipTrigger asChild>
															<Button
																size="icon"
																variant="ghost"
																className="h-7 w-7"
																onClick={() => handleReindex(doc)}
															>
																<RotateCcw className="h-3.5 w-3.5" />
															</Button>
														</TooltipTrigger>
														<TooltipContent
															side="bottom"
															className="text-[10px]"
														>
															Re-index Document
														</TooltipContent>
													</Tooltip>

													<Tooltip>
														<TooltipTrigger asChild>
															<Button
																size="icon"
																variant="ghost"
																className="h-7 w-7 hover:text-destructive"
																title="Delete"
																onClick={() => setDeleteId(doc.id)}
															>
																<Trash2 className="h-3.5 w-3.5" />
															</Button>
														</TooltipTrigger>
														<TooltipContent
															side="bottom"
															className="text-[10px]"
														>
															Delete Document
														</TooltipContent>
													</Tooltip>
												</div>
											</td>
										</tr>
									);
								})
							) : (
								<tr>
									<td colSpan={6} className="px-6 py-16 text-center">
										<div className="mx-auto flex max-w-xs flex-col items-center">
											<div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-border bg-muted">
												<DatabaseZap className="h-5 w-5 text-muted-foreground" />
											</div>
											<p className="mt-4 text-[14px] font-medium text-foreground">
												{search
													? "No documents match your search"
													: "No documents yet"}
											</p>
											<p className="mt-1.5 text-[12px] leading-5 text-muted-foreground">
												{search
													? "Try a different search term."
													: "Upload documents from the Query Playground to track them here."}
											</p>
										</div>
									</td>
								</tr>
							)}
						</tbody>
					</table>
				</div>
			</div>

			{/* Metadata preview dialog */}
			<Dialog
				open={Boolean(previewDoc)}
				onOpenChange={(open) => !open && setPreviewDoc(null)}
			>
				<DialogContent className="max-w-lg">
					<DialogHeader>
						<DialogTitle className="flex items-center gap-2">
							<FileText className="h-4 w-4 text-primary" />
							{previewDoc?.name}
						</DialogTitle>
						<DialogDescription>
							Document metadata captured from the ingestion response.
						</DialogDescription>
					</DialogHeader>
					<pre className="mt-2 max-h-[360px] overflow-auto rounded-lg border border-border bg-muted p-4 font-mono text-[11px] leading-5 text-muted-foreground">
						{JSON.stringify(previewDoc, null, 2)}
					</pre>
				</DialogContent>
			</Dialog>

			{/* Delete confirm dialog */}
			<Dialog
				open={Boolean(deleteId)}
				onOpenChange={(open) => !open && setDeleteId(null)}
			>
				<DialogContent className="max-w-sm">
					<DialogHeader>
						<DialogTitle>Remove document?</DialogTitle>
						<DialogDescription>
							This permanently removes the document and its indexed chunks from
							retrieval.
						</DialogDescription>
					</DialogHeader>
					<div className="mt-4 flex justify-end gap-2">
						<Button
							variant="outline"
							size="sm"
							disabled={isDeleting}
							onClick={() => setDeleteId(null)}
						>
							Cancel
						</Button>
						<Button
							variant="destructive"
							size="sm"
							disabled={isDeleting}
							onClick={() => void confirmDelete()}
						>
							{isDeleting ? (
								<>
									<Loader2 className="mr-1.5 h-3 w-3 animate-spin" />
									Removing…
								</>
							) : (
								"Remove"
							)}
						</Button>
					</div>
				</DialogContent>
			</Dialog>
		</>
	);
}
