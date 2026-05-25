flowchart TD
    subgraph FileIngestion["FILE INGESTION ENTRY"]
        START([Document Input]) --> DETECT_FORMAT{Detect File Format}
        DETECT_FORMAT -->|".pdf"| PDF_ENTRY[PDF Pipeline]
        DETECT_FORMAT -->|".docx"| DOCX_ENTRY[DOCX Pipeline]
        DETECT_FORMAT -->|".md"| MD_ENTRY[Markdown Pipeline]
        DETECT_FORMAT -->|".html/.htm"| HTML_ENTRY[HTML Pipeline]
        DETECT_FORMAT -->|"Unknown"| FALLBACK_MAGIC[Magic Byte Detection]
        FALLBACK_MAGIC --> DETECT_FORMAT
        FALLBACK_MAGIC -->|"Unidentifiable"| REJECT_FILE([Reject: Unsupported Format])
    end

    subgraph PDFValidation["PDF VALIDATION"]
        PDF_ENTRY --> PDF_INTEGRITY{xref table valid?}
        PDF_INTEGRITY -->|"No"| PDF_REPAIR[Attempt repair: pikepdf]
        PDF_REPAIR --> PDF_REPAIR_CHECK{Repair successful?}
        PDF_REPAIR_CHECK -->|"No"| REJECT_CORRUPTED([Reject: Unrecoverable PDF])
        PDF_REPAIR_CHECK -->|"Yes"| PDF_ENCRYPTED
        PDF_INTEGRITY -->|"Yes"| PDF_ENCRYPTED{Encrypted/Password?}
        PDF_ENCRYPTED -->|"Yes + No Key"| REJECT_ENCRYPTED([Reject: Encrypted])
        PDF_ENCRYPTED -->|"Yes + Key Provided"| PDF_DECRYPT[Decrypt: pikepdf]
        PDF_DECRYPT --> PDF_SIZE_CHECK
        PDF_ENCRYPTED -->|"No"| PDF_SIZE_CHECK{Page count > 500?}
        PDF_SIZE_CHECK -->|"Yes"| PDF_STREAMING_MODE[Enable streaming/chunked processing]
        PDF_SIZE_CHECK -->|"No"| PDF_SCAN_DETECT
        PDF_STREAMING_MODE --> PDF_SCAN_DETECT
    end

    subgraph PDFScanDetection["PDF SCAN DETECTION"]
        PDF_SCAN_DETECT[Analyze pages] --> PDF_TEXT_EXTRACT_SAMPLE[Extract text: PyMuPDF sample 5 pages]
        PDF_TEXT_EXTRACT_SAMPLE --> PDF_CHAR_DENSITY{Char density > 50 chars/page?}
        PDF_CHAR_DENSITY -->|"No"| PDF_IMAGE_RATIO{Image area ratio > 0.8?}
        PDF_IMAGE_RATIO -->|"Yes"| PDF_HIDDEN_OCR{Hidden OCR layer present?}
        PDF_HIDDEN_OCR -->|"Yes"| PDF_OCR_QUALITY_CHECK{OCR layer confidence > 0.85?}
        PDF_OCR_QUALITY_CHECK -->|"Yes"| PDF_DIGITAL_BORN[Treat as digital-born]
        PDF_OCR_QUALITY_CHECK -->|"No"| PDF_NEEDS_OCR[Requires fresh OCR]
        PDF_HIDDEN_OCR -->|"No"| PDF_NEEDS_OCR
        PDF_IMAGE_RATIO -->|"No"| PDF_VECTOR_CHECK{Vector graphics dominant?}
        PDF_VECTOR_CHECK -->|"Yes"| PDF_DIGITAL_BORN
        PDF_VECTOR_CHECK -->|"No"| PDF_NEEDS_OCR
        PDF_CHAR_DENSITY -->|"Yes"| PDF_MIXED_CHECK{Scanned page ratio > 0.3?}
        PDF_MIXED_CHECK -->|"Yes"| PDF_MIXED_MODE[Mixed: selective OCR]
        PDF_MIXED_CHECK -->|"No"| PDF_DIGITAL_BORN
    end

    subgraph PDFContentClassification["PDF CONTENT CLASSIFICATION"]
        PDF_DIGITAL_BORN --> PDF_LAYOUT_ANALYSIS[Layout analysis: Docling]
        PDF_NEEDS_OCR --> PDF_OCR_PIPELINE
        PDF_MIXED_MODE --> PDF_HYBRID_EXTRACT

        PDF_LAYOUT_ANALYSIS --> PDF_COLUMN_DETECT{Column count >= 2?}
        PDF_COLUMN_DETECT -->|"Yes"| PDF_ACADEMIC_CHECK{Heading: Abstract/References?}
        PDF_ACADEMIC_CHECK -->|"Yes"| PDF_CLASS_SCIENTIFIC[Class: Scientific Paper]
        PDF_ACADEMIC_CHECK -->|"No"| PDF_NEWS_MAG_CHECK{Short paragraphs + images?}
        PDF_NEWS_MAG_CHECK -->|"Yes"| PDF_CLASS_MAGAZINE[Class: Magazine/Newsletter]
        PDF_NEWS_MAG_CHECK -->|"No"| PDF_CLASS_MULTICOLUMN[Class: Multi-column Document]

        PDF_COLUMN_DETECT -->|"No"| PDF_TABLE_RATIO{Table area ratio > 0.35?}
        PDF_TABLE_RATIO -->|"Yes"| PDF_FORM_CHECK{Form field density > 0.2?}
        PDF_FORM_CHECK -->|"Yes"| PDF_CLASS_FORM[Class: Form-based Document]
        PDF_FORM_CHECK -->|"No"| PDF_INVOICE_CHECK{Currency symbols + line items?}
        PDF_INVOICE_CHECK -->|"Yes"| PDF_CLASS_INVOICE[Class: Invoice/Financial]
        PDF_INVOICE_CHECK -->|"No"| PDF_CLASS_TABLE_HEAVY[Class: Table-heavy Document]

        PDF_TABLE_RATIO -->|"No"| PDF_LEGAL_CHECK{Section numbering + definitions?}
        PDF_LEGAL_CHECK -->|"Yes"| PDF_CLASS_LEGAL[Class: Legal Contract]
        PDF_LEGAL_CHECK -->|"No"| PDF_HEADING_FREQ{Heading frequency > 1 per 500 tokens?}
        PDF_HEADING_FREQ -->|"Yes"| PDF_CODE_CHECK{Code block density > 0.15?}
        PDF_CODE_CHECK -->|"Yes"| PDF_CLASS_TECHDOC[Class: Technical Documentation]
        PDF_CODE_CHECK -->|"No"| PDF_CLASS_STRUCTURED[Class: Structured Report]
        PDF_HEADING_FREQ -->|"No"| PDF_RESUME_CHECK{Single page + contact info + sections?}
        PDF_RESUME_CHECK -->|"Yes"| PDF_CLASS_RESUME[Class: Resume/CV]
        PDF_RESUME_CHECK -->|"No"| PDF_MATH_CHECK{Math notation density > 0.1?}
        PDF_MATH_CHECK -->|"Yes"| PDF_CLASS_MATH[Class: Math-heavy Document]
        PDF_MATH_CHECK -->|"No"| PDF_IMAGE_TEXT_RATIO{Image/text ratio > 0.6?}
        PDF_IMAGE_TEXT_RATIO -->|"Yes"| PDF_CLASS_IMAGE_HEAVY[Class: Image-heavy Document]
        PDF_IMAGE_TEXT_RATIO -->|"No"| PDF_TEXT_DENSITY_LOW{Text density < 100 chars/page?}
        PDF_TEXT_DENSITY_LOW -->|"Yes"| PDF_CLASS_PRESENTATION[Class: Presentation-style]
        PDF_TEXT_DENSITY_LOW -->|"No"| PDF_CLASS_PROSE[Class: Plain Prose]
    end

    subgraph PDFOCRPipeline["PDF OCR PIPELINE"]
        PDF_OCR_PIPELINE[OCR Required] --> PDF_ROTATION_CHECK{Page rotation detected?}
        PDF_ROTATION_CHECK -->|"Yes"| PDF_DESKEW[Deskew: Surya]
        PDF_ROTATION_CHECK -->|"No"| PDF_HANDWRITING_CHECK
        PDF_DESKEW --> PDF_HANDWRITING_CHECK{Handwriting detected?}
        PDF_HANDWRITING_CHECK -->|"Yes"| PDF_OCR_HANDWRITING[OCR: Surya + TrOCR ensemble]
        PDF_HANDWRITING_CHECK -->|"No"| PDF_LANG_DETECT{Multilingual content?}
        PDF_LANG_DETECT -->|"Yes"| PDF_OCR_MULTI[OCR: PaddleOCR multilingual]
        PDF_LANG_DETECT -->|"No"| PDF_NOISE_CHECK{Noise ratio > 0.2?}
        PDF_NOISE_CHECK -->|"Yes"| PDF_PREPROCESS[Preprocess: denoise + binarize]
        PDF_PREPROCESS --> PDF_OCR_STANDARD
        PDF_NOISE_CHECK -->|"No"| PDF_OCR_STANDARD[OCR: Surya]

        PDF_OCR_STANDARD --> PDF_OCR_CONFIDENCE{OCR confidence >= 0.85?}
        PDF_OCR_MULTI --> PDF_OCR_CONFIDENCE
        PDF_OCR_HANDWRITING --> PDF_OCR_CONFIDENCE_LOW{OCR confidence >= 0.70?}

        PDF_OCR_CONFIDENCE -->|"No"| PDF_OCR_FALLBACK[Fallback OCR: PaddleOCR]
        PDF_OCR_FALLBACK --> PDF_OCR_ENSEMBLE{Ensemble confidence >= 0.80?}
        PDF_OCR_ENSEMBLE -->|"No"| PDF_OCR_FLAG[Flag: Low OCR quality]
        PDF_OCR_ENSEMBLE -->|"Yes"| PDF_OCR_COMPLETE
        PDF_OCR_CONFIDENCE -->|"Yes"| PDF_OCR_COMPLETE[OCR Complete]
        PDF_OCR_CONFIDENCE_LOW -->|"No"| PDF_OCR_FLAG
        PDF_OCR_CONFIDENCE_LOW -->|"Yes"| PDF_OCR_COMPLETE
        PDF_OCR_FLAG --> PDF_OCR_COMPLETE
    end

    subgraph PDFHybridExtraction["PDF HYBRID EXTRACTION"]
        PDF_HYBRID_EXTRACT[Mixed Scanned/Digital] --> PDF_PAGE_CLASSIFY[Classify each page]
        PDF_PAGE_CLASSIFY --> PDF_DIGITAL_PAGES[Digital pages: PyMuPDF]
        PDF_PAGE_CLASSIFY --> PDF_SCANNED_PAGES[Scanned pages: OCR pipeline]
        PDF_DIGITAL_PAGES --> PDF_MERGE_STREAMS
        PDF_SCANNED_PAGES --> PDF_OCR_PIPELINE
        PDF_OCR_COMPLETE --> PDF_MERGE_STREAMS[Merge extraction streams]
    end

    subgraph PDFParsingStrategy["PDF PARSING STRATEGY"]
        PDF_CLASS_SCIENTIFIC --> PDF_PARSE_SCIENTIFIC[Parser: GROBID + Docling]
        PDF_CLASS_MAGAZINE --> PDF_PARSE_LAYOUT[Parser: Docling layout-aware]
        PDF_CLASS_MULTICOLUMN --> PDF_PARSE_LAYOUT
        PDF_CLASS_FORM --> PDF_PARSE_FORM[Parser: Docling + form field extraction]
        PDF_CLASS_INVOICE --> PDF_PARSE_INVOICE[Parser: Docling + Camelot tables]
        PDF_CLASS_TABLE_HEAVY --> PDF_PARSE_TABLES[Parser: Docling + Camelot + Tabula ensemble]
        PDF_CLASS_LEGAL --> PDF_PARSE_LEGAL[Parser: Docling + section extraction]
        PDF_CLASS_TECHDOC --> PDF_PARSE_TECHDOC[Parser: Docling + code block detection]
        PDF_CLASS_STRUCTURED --> PDF_PARSE_STRUCTURED[Parser: Docling]
        PDF_CLASS_RESUME --> PDF_PARSE_RESUME[Parser: Docling + entity extraction]
        PDF_CLASS_MATH --> PDF_PARSE_MATH[Parser: Nougat + Docling]
        PDF_CLASS_IMAGE_HEAVY --> PDF_PARSE_IMAGE[Parser: Marker + image captioning]
        PDF_CLASS_PRESENTATION --> PDF_PARSE_PRESENTATION[Parser: Marker page-aware]
        PDF_CLASS_PROSE --> PDF_PARSE_PROSE[Parser: PyMuPDF fast extract]
        PDF_MERGE_STREAMS --> PDF_READING_ORDER
    end

    subgraph PDFTableExtraction["PDF TABLE EXTRACTION"]
        PDF_PARSE_TABLES --> PDF_TABLE_DETECT[Detect table regions]
        PDF_PARSE_INVOICE --> PDF_TABLE_DETECT
        PDF_TABLE_DETECT --> PDF_TABLE_BORDERED{Bordered tables > 50%?}
        PDF_TABLE_BORDERED -->|"Yes"| PDF_TABLE_CAMELOT[Extract: Camelot lattice]
        PDF_TABLE_BORDERED -->|"No"| PDF_TABLE_BORDERLESS{Clear column alignment?}
        PDF_TABLE_BORDERLESS -->|"Yes"| PDF_TABLE_CAMELOT_STREAM[Extract: Camelot stream]
        PDF_TABLE_BORDERLESS -->|"No"| PDF_TABLE_NESTED{Nested tables detected?}
        PDF_TABLE_NESTED -->|"Yes"| PDF_TABLE_DOCLING[Extract: Docling table model]
        PDF_TABLE_NESTED -->|"No"| PDF_TABLE_ENSEMBLE[Ensemble: Camelot + Tabula + Docling]

        PDF_TABLE_CAMELOT --> PDF_TABLE_VALIDATE
        PDF_TABLE_CAMELOT_STREAM --> PDF_TABLE_VALIDATE
        PDF_TABLE_DOCLING --> PDF_TABLE_VALIDATE
        PDF_TABLE_ENSEMBLE --> PDF_TABLE_VALIDATE

        PDF_TABLE_VALIDATE{Table extraction confidence > 0.8?}
        PDF_TABLE_VALIDATE -->|"No"| PDF_TABLE_RETRY[Retry: alternate method]
        PDF_TABLE_RETRY --> PDF_TABLE_FINAL
        PDF_TABLE_VALIDATE -->|"Yes"| PDF_TABLE_FINAL[Tables extracted]
    end

    subgraph PDFReadingOrder["PDF READING ORDER"]
        PDF_PARSE_SCIENTIFIC --> PDF_READING_ORDER
        PDF_PARSE_LAYOUT --> PDF_READING_ORDER
        PDF_PARSE_FORM --> PDF_READING_ORDER
        PDF_PARSE_LEGAL --> PDF_READING_ORDER
        PDF_PARSE_TECHDOC --> PDF_READING_ORDER
        PDF_PARSE_STRUCTURED --> PDF_READING_ORDER
        PDF_PARSE_RESUME --> PDF_READING_ORDER
        PDF_PARSE_MATH --> PDF_READING_ORDER
        PDF_PARSE_IMAGE --> PDF_READING_ORDER
        PDF_PARSE_PRESENTATION --> PDF_READING_ORDER
        PDF_PARSE_PROSE --> PDF_READING_ORDER
        PDF_TABLE_FINAL --> PDF_READING_ORDER

        PDF_READING_ORDER[Reading Order Analysis] --> PDF_RO_CONFIDENCE{Reading order confidence > 0.9?}
        PDF_RO_CONFIDENCE -->|"No"| PDF_RO_RECONSTRUCT[Reconstruct: LayoutParser]
        PDF_RO_CONFIDENCE -->|"Yes"| PDF_HEADER_FOOTER
        PDF_RO_RECONSTRUCT --> PDF_HEADER_FOOTER
    end

    subgraph PDFCleanup["PDF CLEANUP"]
        PDF_HEADER_FOOTER[Detect headers/footers] --> PDF_HF_REPEAT{Repeated elements > 0.7 pages?}
        PDF_HF_REPEAT -->|"Yes"| PDF_HF_REMOVE[Remove repeated headers/footers]
        PDF_HF_REPEAT -->|"No"| PDF_WATERMARK
        PDF_HF_REMOVE --> PDF_WATERMARK{Watermark detected?}
        PDF_WATERMARK -->|"Yes"| PDF_WM_REMOVE[Remove watermark text]
        PDF_WATERMARK -->|"No"| PDF_FOOTNOTE
        PDF_WM_REMOVE --> PDF_FOOTNOTE{Footnotes present?}
        PDF_FOOTNOTE -->|"Yes"| PDF_FN_INLINE[Inline or preserve footnotes]
        PDF_FOOTNOTE -->|"No"| PDF_NORMALIZE
        PDF_FN_INLINE --> PDF_NORMALIZE[Normalize to structured format]
    end

    subgraph DOCXPipeline["DOCX PIPELINE"]
        DOCX_ENTRY --> DOCX_INTEGRITY{Valid OOXML structure?}
        DOCX_INTEGRITY -->|"No"| DOCX_REPAIR[Attempt repair: python-docx]
        DOCX_REPAIR --> DOCX_REPAIR_CHECK{Repair successful?}
        DOCX_REPAIR_CHECK -->|"No"| REJECT_DOCX([Reject: Corrupted DOCX])
        DOCX_REPAIR_CHECK -->|"Yes"| DOCX_PROTECTED
        DOCX_INTEGRITY -->|"Yes"| DOCX_PROTECTED{Document protected?}
        DOCX_PROTECTED -->|"Yes + No Key"| REJECT_DOCX_PROTECTED([Reject: Protected])
        DOCX_PROTECTED -->|"No"| DOCX_ANALYZE

        DOCX_ANALYZE[Analyze structure: python-docx] --> DOCX_EMBEDDED{Embedded objects present?}
        DOCX_EMBEDDED -->|"Yes"| DOCX_EXTRACT_EMBEDDED[Extract embedded: images/charts]
        DOCX_EMBEDDED -->|"No"| DOCX_CLASSIFY
        DOCX_EXTRACT_EMBEDDED --> DOCX_CLASSIFY

        DOCX_CLASSIFY[Classify content] --> DOCX_TABLE_RATIO{Table area ratio > 0.35?}
        DOCX_TABLE_RATIO -->|"Yes"| DOCX_CLASS_TABLE[Class: Table-heavy]
        DOCX_TABLE_RATIO -->|"No"| DOCX_HEADING_HIER{Heading hierarchy depth > 3?}
        DOCX_HEADING_HIER -->|"Yes"| DOCX_CLASS_STRUCTURED[Class: Structured Document]
        DOCX_HEADING_HIER -->|"No"| DOCX_LIST_DENSE{List density > 0.3?}
        DOCX_LIST_DENSE -->|"Yes"| DOCX_CLASS_LIST[Class: List-heavy]
        DOCX_LIST_DENSE -->|"No"| DOCX_CLASS_PROSE[Class: Prose Document]

        DOCX_CLASS_TABLE --> DOCX_PARSE_TABLE[Parser: Docling + python-docx tables]
        DOCX_CLASS_STRUCTURED --> DOCX_PARSE_STRUCTURED[Parser: Docling structure-aware]
        DOCX_CLASS_LIST --> DOCX_PARSE_LIST[Parser: python-docx + list preservation]
        DOCX_CLASS_PROSE --> DOCX_PARSE_PROSE[Parser: mammoth semantic]

        DOCX_PARSE_TABLE --> DOCX_NORMALIZE
        DOCX_PARSE_STRUCTURED --> DOCX_NORMALIZE
        DOCX_PARSE_LIST --> DOCX_NORMALIZE
        DOCX_PARSE_PROSE --> DOCX_NORMALIZE
        DOCX_NORMALIZE[Normalize to structured format]
    end

    subgraph MarkdownPipeline["MARKDOWN PIPELINE"]
        MD_ENTRY --> MD_VALIDATE{Valid UTF-8?}
        MD_VALIDATE -->|"No"| MD_DECODE_FIX[Fix encoding: chardet + decode]
        MD_VALIDATE -->|"Yes"| MD_SIZE_CHECK
        MD_DECODE_FIX --> MD_SIZE_CHECK{File size > 1MB?}
        MD_SIZE_CHECK -->|"Yes"| MD_STREAMING[Enable streaming parse]
        MD_SIZE_CHECK -->|"No"| MD_PARSE_TREE
        MD_STREAMING --> MD_PARSE_TREE

        MD_PARSE_TREE[Parse AST: markdown-it-py] --> MD_SYNTAX_CHECK{Syntax errors > 5%?}
        MD_SYNTAX_CHECK -->|"Yes"| MD_REPAIR[Repair: mdformat]
        MD_SYNTAX_CHECK -->|"No"| MD_CLASSIFY
        MD_REPAIR --> MD_CLASSIFY

        MD_CLASSIFY[Classify content] --> MD_CODE_RATIO{Code block ratio > 0.4?}
        MD_CODE_RATIO -->|"Yes"| MD_CLASS_CODE[Class: Code Documentation]
        MD_CODE_RATIO -->|"No"| MD_HEADING_FREQ{Heading frequency > 1 per 300 tokens?}
        MD_HEADING_FREQ -->|"Yes"| MD_LINK_DENSE{Internal link density > 0.2?}
        MD_LINK_DENSE -->|"Yes"| MD_CLASS_KB[Class: Knowledge Base]
        MD_LINK_DENSE -->|"No"| MD_CLASS_DOCS[Class: Documentation]
        MD_HEADING_FREQ -->|"No"| MD_TABLE_PRESENT{Markdown tables present?}
        MD_TABLE_PRESENT -->|"Yes"| MD_CLASS_STRUCTURED[Class: Structured Markdown]
        MD_TABLE_PRESENT -->|"No"| MD_CLASS_PROSE[Class: Prose Markdown]

        MD_CLASS_CODE --> MD_PARSE_CODE[Parser: tree-sitter code-aware]
        MD_CLASS_KB --> MD_PARSE_KB[Parser: markdown-it-py + link graph]
        MD_CLASS_DOCS --> MD_PARSE_DOCS[Parser: markdown-it-py heading-aware]
        MD_CLASS_STRUCTURED --> MD_PARSE_TABLE[Parser: markdown-it-py + table extract]
        MD_CLASS_PROSE --> MD_PARSE_PROSE[Parser: markdown-it-py standard]

        MD_PARSE_CODE --> MD_NORMALIZE
        MD_PARSE_KB --> MD_NORMALIZE
        MD_PARSE_DOCS --> MD_NORMALIZE
        MD_PARSE_TABLE --> MD_NORMALIZE
        MD_PARSE_PROSE --> MD_NORMALIZE
        MD_NORMALIZE[Normalize to structured format]
    end

    subgraph HTMLPipeline["HTML PIPELINE"]
        HTML_ENTRY --> HTML_VALIDATE{Valid HTML structure?}
        HTML_VALIDATE -->|"No"| HTML_REPAIR[Repair: BeautifulSoup]
        HTML_VALIDATE -->|"Yes"| HTML_DYNAMIC_CHECK
        HTML_REPAIR --> HTML_DYNAMIC_CHECK

        HTML_DYNAMIC_CHECK{JS rendering required?} -->|"Yes"| HTML_RENDER[Render: Playwright]
        HTML_DYNAMIC_CHECK -->|"No"| HTML_SIZE_CHECK
        HTML_RENDER --> HTML_SIZE_CHECK{DOM nodes > 50000?}
        HTML_SIZE_CHECK -->|"Yes"| HTML_STREAMING[Enable streaming parse]
        HTML_SIZE_CHECK -->|"No"| HTML_ANALYZE
        HTML_STREAMING --> HTML_ANALYZE

        HTML_ANALYZE[Analyze DOM: BeautifulSoup] --> HTML_LINK_DENSITY{Link density > 0.3?}
        HTML_LINK_DENSITY -->|"Yes"| HTML_CLASS_NAV[Class: Navigation-heavy]
        HTML_LINK_DENSITY -->|"No"| HTML_BOILER_RATIO{Boilerplate ratio > 0.4?}
        HTML_BOILER_RATIO -->|"Yes"| HTML_CLASS_BOILER[Class: Boilerplate-heavy]
        HTML_BOILER_RATIO -->|"No"| HTML_CODE_CHECK{Code block density > 0.25?}
        HTML_CODE_CHECK -->|"Yes"| HTML_CLASS_CODE[Class: Code Documentation]
        HTML_CODE_CHECK -->|"No"| HTML_TABLE_CHECK{Table element ratio > 0.3?}
        HTML_TABLE_CHECK -->|"Yes"| HTML_CLASS_TABLE[Class: Table-heavy HTML]
        HTML_TABLE_CHECK -->|"No"| HTML_ARTICLE_CHECK{Article/main tag present?}
        HTML_ARTICLE_CHECK -->|"Yes"| HTML_CLASS_ARTICLE[Class: Article HTML]
        HTML_ARTICLE_CHECK -->|"No"| HTML_TEMPLATE_SIM{Template similarity > 0.7?}
        HTML_TEMPLATE_SIM -->|"Yes"| HTML_CLASS_TEMPLATE[Class: Templated HTML]
        HTML_TEMPLATE_SIM -->|"No"| HTML_CLASS_GENERIC[Class: Generic HTML]

        HTML_CLASS_NAV --> HTML_EXTRACT_NAV[Extract: readability-lxml + nav filter]
        HTML_CLASS_BOILER --> HTML_EXTRACT_BOILER[Extract: trafilatura aggressive]
        HTML_CLASS_CODE --> HTML_EXTRACT_CODE[Extract: BeautifulSoup code-preserve]
        HTML_CLASS_TABLE --> HTML_EXTRACT_TABLE[Extract: BeautifulSoup + table parse]
        HTML_CLASS_ARTICLE --> HTML_EXTRACT_ARTICLE[Extract: trafilatura standard]
        HTML_CLASS_TEMPLATE --> HTML_EXTRACT_TEMPLATE[Extract: boilerpy3 + custom rules]
        HTML_CLASS_GENERIC --> HTML_EXTRACT_GENERIC[Extract: trafilatura + readability ensemble]

        HTML_EXTRACT_NAV --> HTML_TO_MD
        HTML_EXTRACT_BOILER --> HTML_TO_MD
        HTML_EXTRACT_CODE --> HTML_TO_MD
        HTML_EXTRACT_TABLE --> HTML_TO_MD
        HTML_EXTRACT_ARTICLE --> HTML_TO_MD
        HTML_EXTRACT_TEMPLATE --> HTML_TO_MD
        HTML_EXTRACT_GENERIC --> HTML_TO_MD
        HTML_TO_MD[Convert: markdownify] --> HTML_NORMALIZE
        HTML_NORMALIZE[Normalize to structured format]
    end

    subgraph StructuralNormalization["STRUCTURAL NORMALIZATION"]
        PDF_NORMALIZE --> STRUCT_NORMALIZE
        DOCX_NORMALIZE --> STRUCT_NORMALIZE
        MD_NORMALIZE --> STRUCT_NORMALIZE
        HTML_NORMALIZE --> STRUCT_NORMALIZE

        STRUCT_NORMALIZE[Unified Document Model] --> STRUCT_HEADING_CHECK{Heading hierarchy valid?}
        STRUCT_HEADING_CHECK -->|"No"| STRUCT_HEADING_REPAIR[Repair heading levels]
        STRUCT_HEADING_CHECK -->|"Yes"| STRUCT_SECTION_BOUNDS
        STRUCT_HEADING_REPAIR --> STRUCT_SECTION_BOUNDS

        STRUCT_SECTION_BOUNDS[Define section boundaries] --> STRUCT_SEMANTIC_UNITS[Identify semantic units]
        STRUCT_SEMANTIC_UNITS --> STRUCT_CROSS_REF{Cross-references present?}
        STRUCT_CROSS_REF -->|"Yes"| STRUCT_RESOLVE_REF[Resolve cross-references]
        STRUCT_CROSS_REF -->|"No"| STRUCT_METADATA
        STRUCT_RESOLVE_REF --> STRUCT_METADATA
    end

    subgraph MetadataExtraction["METADATA EXTRACTION"]
        STRUCT_METADATA[Extract Metadata] --> META_TITLE{Title extractable?}
        META_TITLE -->|"Yes"| META_AUTHOR
        META_TITLE -->|"No"| META_TITLE_INFER[Infer from first heading]
        META_TITLE_INFER --> META_AUTHOR

        META_AUTHOR{Author/creator present?} -->|"Yes"| META_DATE
        META_AUTHOR -->|"No"| META_DATE

        META_DATE{Date extractable?} -->|"Yes"| META_LANG
        META_DATE -->|"No"| META_LANG

        META_LANG[Detect language: langdetect] --> META_ENTITIES{Named entities relevant?}
        META_ENTITIES -->|"Yes"| META_NER[Extract entities: spaCy/GLiNER]
        META_ENTITIES -->|"No"| META_KEYWORDS
        META_NER --> META_KEYWORDS

        META_KEYWORDS[Extract keywords: YAKE/KeyBERT] --> META_SUMMARY{Doc length > 2000 tokens?}
        META_SUMMARY -->|"Yes"| META_GEN_SUMMARY[Generate summary embedding]
        META_SUMMARY -->|"No"| META_COMPLETE
        META_GEN_SUMMARY --> META_COMPLETE[Metadata complete]
    end

    subgraph ChunkingStrategy["CHUNKING STRATEGY SELECTION"]
        META_COMPLETE --> CHUNK_ROUTE

        CHUNK_ROUTE{Document class?}

        CHUNK_ROUTE -->|"Scientific Paper"| CHUNK_SCIENTIFIC
        CHUNK_ROUTE -->|"Legal Contract"| CHUNK_LEGAL
        CHUNK_ROUTE -->|"Technical Docs"| CHUNK_TECHDOC
        CHUNK_ROUTE -->|"Code Documentation"| CHUNK_CODE
        CHUNK_ROUTE -->|"Knowledge Base"| CHUNK_KB
        CHUNK_ROUTE -->|"Table-heavy"| CHUNK_TABLE
        CHUNK_ROUTE -->|"Form-based"| CHUNK_FORM
        CHUNK_ROUTE -->|"Invoice/Financial"| CHUNK_INVOICE
        CHUNK_ROUTE -->|"Resume/CV"| CHUNK_RESUME
        CHUNK_ROUTE -->|"Math-heavy"| CHUNK_MATH
        CHUNK_ROUTE -->|"Presentation"| CHUNK_PRESENTATION
        CHUNK_ROUTE -->|"Image-heavy"| CHUNK_IMAGE
        CHUNK_ROUTE -->|"Prose"| CHUNK_PROSE
        CHUNK_ROUTE -->|"Structured Report"| CHUNK_STRUCTURED
        CHUNK_ROUTE -->|"Multi-column"| CHUNK_MULTICOLUMN
        CHUNK_ROUTE -->|"Other"| CHUNK_DEFAULT

        subgraph ChunkingStrategies["CHUNKING IMPLEMENTATIONS"]
            CHUNK_SCIENTIFIC[Scientific Paper] --> CHUNK_SCI_STRAT[Citation-aware + section-preserving chunking]
            CHUNK_SCI_STRAT --> CHUNK_SCI_PARAMS["Target: 512 tokens, overlap: 64, preserve: abstract/methods/results"]

            CHUNK_LEGAL[Legal Contract] --> CHUNK_LEGAL_STRAT[Hierarchical + clause-preserving chunking]
            CHUNK_LEGAL_STRAT --> CHUNK_LEGAL_PARAMS["Target: 384 tokens, overlap: 48, preserve: clause boundaries"]

            CHUNK_TECHDOC[Technical Docs] --> CHUNK_TECH_STRAT[Heading-aware + code-block-preserving chunking]
            CHUNK_TECH_STRAT --> CHUNK_TECH_PARAMS["Target: 512 tokens, overlap: 64, preserve: code blocks intact"]

            CHUNK_CODE[Code Documentation] --> CHUNK_CODE_STRAT[AST-aware chunking]
            CHUNK_CODE_STRAT --> CHUNK_CODE_PARAMS["Target: 384 tokens, overlap: 32, preserve: function/class scope"]

            CHUNK_KB[Knowledge Base] --> CHUNK_KB_STRAT[Semantic chunking + link-graph-aware]
            CHUNK_KB_STRAT --> CHUNK_KB_PARAMS["Target: 256 tokens, overlap: 32, cross-link metadata"]

            CHUNK_TABLE[Table-heavy] --> CHUNK_TABLE_STRAT[Table-aware chunking]
            CHUNK_TABLE_STRAT --> CHUNK_TABLE_PARAMS["Tables: atomic chunks, text: 512 tokens, preserve: row context"]

            CHUNK_FORM[Form-based] --> CHUNK_FORM_STRAT[Field-group chunking]
            CHUNK_FORM_STRAT --> CHUNK_FORM_PARAMS["Target: 256 tokens, preserve: field-value pairs"]

            CHUNK_INVOICE[Invoice] --> CHUNK_INVOICE_STRAT[Line-item-aware chunking]
            CHUNK_INVOICE_STRAT --> CHUNK_INVOICE_PARAMS["Header: single chunk, line items: grouped chunks"]

            CHUNK_RESUME[Resume] --> CHUNK_RESUME_STRAT[Section-preserving chunking]
            CHUNK_RESUME_STRAT --> CHUNK_RESUME_PARAMS["Target: 256 tokens, preserve: section integrity"]

            CHUNK_MATH[Math-heavy] --> CHUNK_MATH_STRAT[Equation-preserving chunking]
            CHUNK_MATH_STRAT --> CHUNK_MATH_PARAMS["Target: 384 tokens, preserve: equation + context"]

            CHUNK_PRESENTATION[Presentation] --> CHUNK_PRES_STRAT[Page-aware chunking]
            CHUNK_PRES_STRAT --> CHUNK_PRES_PARAMS["Each page: separate chunk with slide context"]

            CHUNK_IMAGE[Image-heavy] --> CHUNK_IMG_STRAT[Image-caption-aware chunking]
            CHUNK_IMG_STRAT --> CHUNK_IMG_PARAMS["Images: atomic with caption, text: 512 tokens"]

            CHUNK_PROSE[Prose] --> CHUNK_PROSE_STRAT[Recursive semantic chunking]
            CHUNK_PROSE_STRAT --> CHUNK_PROSE_PARAMS["Target: 512 tokens, overlap: 64, sentence boundary"]

            CHUNK_STRUCTURED[Structured Report] --> CHUNK_STRUCT_STRAT[Section-hierarchy chunking]
            CHUNK_STRUCT_STRAT --> CHUNK_STRUCT_PARAMS["Target: 512 tokens, preserve: section hierarchy"]

            CHUNK_MULTICOLUMN[Multi-column] --> CHUNK_MULTI_STRAT[Layout-aware chunking]
            CHUNK_MULTI_STRAT --> CHUNK_MULTI_PARAMS["Target: 512 tokens, reading order: respected"]

            CHUNK_DEFAULT[Default] --> CHUNK_DEFAULT_STRAT[Sentence-window chunking]
            CHUNK_DEFAULT_STRAT --> CHUNK_DEFAULT_PARAMS["Target: 512 tokens, overlap: 64, fallback: character split"]
        end
    end

    subgraph ChunkValidation["CHUNK VALIDATION"]
        CHUNK_SCI_PARAMS --> CHUNK_VALIDATE
        CHUNK_LEGAL_PARAMS --> CHUNK_VALIDATE
        CHUNK_TECH_PARAMS --> CHUNK_VALIDATE
        CHUNK_CODE_PARAMS --> CHUNK_VALIDATE
        CHUNK_KB_PARAMS --> CHUNK_VALIDATE
        CHUNK_TABLE_PARAMS --> CHUNK_VALIDATE
        CHUNK_FORM_PARAMS --> CHUNK_VALIDATE
        CHUNK_INVOICE_PARAMS --> CHUNK_VALIDATE
        CHUNK_RESUME_PARAMS --> CHUNK_VALIDATE
        CHUNK_MATH_PARAMS --> CHUNK_VALIDATE
        CHUNK_PRES_PARAMS --> CHUNK_VALIDATE
        CHUNK_IMG_PARAMS --> CHUNK_VALIDATE
        CHUNK_PROSE_PARAMS --> CHUNK_VALIDATE
        CHUNK_STRUCT_PARAMS --> CHUNK_VALIDATE
        CHUNK_MULTI_PARAMS --> CHUNK_VALIDATE
        CHUNK_DEFAULT_PARAMS --> CHUNK_VALIDATE

        CHUNK_VALIDATE[Validate chunks] --> CHUNK_SIZE_CHECK{Any chunk > 1024 tokens?}
        CHUNK_SIZE_CHECK -->|"Yes"| CHUNK_SPLIT_LARGE[Split oversized chunks]
        CHUNK_SIZE_CHECK -->|"No"| CHUNK_MIN_CHECK
        CHUNK_SPLIT_LARGE --> CHUNK_MIN_CHECK{Any chunk < 32 tokens?}
        CHUNK_MIN_CHECK -->|"Yes"| CHUNK_MERGE_SMALL[Merge undersized chunks]
        CHUNK_MIN_CHECK -->|"No"| CHUNK_COHERENCE
        CHUNK_MERGE_SMALL --> CHUNK_COHERENCE{Semantic coherence > 0.7?}
        CHUNK_COHERENCE -->|"No"| CHUNK_REBALANCE[Rebalance chunk boundaries]
        CHUNK_COHERENCE -->|"Yes"| CHUNK_COMPLETE
        CHUNK_REBALANCE --> CHUNK_COMPLETE[Chunking complete]
    end

    subgraph PostProcessing["POST-PROCESSING"]
        CHUNK_COMPLETE --> POST_CLEAN

        POST_CLEAN[Clean text] --> POST_UNICODE{Unicode normalization needed?}
        POST_UNICODE -->|"Yes"| POST_NORMALIZE_UNICODE[Normalize: NFC]
        POST_UNICODE -->|"No"| POST_WHITESPACE
        POST_NORMALIZE_UNICODE --> POST_WHITESPACE[Normalize whitespace]

        POST_WHITESPACE --> POST_OCR_NOISE{OCR noise flag set?}
        POST_OCR_NOISE -->|"Yes"| POST_SPELL_CHECK[Spell check + correction]
        POST_OCR_NOISE -->|"No"| POST_DEDUP
        POST_SPELL_CHECK --> POST_DEDUP{Duplicate content > 0.3?}
        POST_DEDUP -->|"Yes"| POST_DEDUP_REMOVE[Remove duplicate passages]
        POST_DEDUP -->|"No"| POST_PARENT_CHILD
        POST_DEDUP_REMOVE --> POST_PARENT_CHILD

        POST_PARENT_CHILD{Hierarchical retrieval needed?}
        POST_PARENT_CHILD -->|"Yes"| POST_CREATE_HIERARCHY[Create parent-child chunks]
        POST_PARENT_CHILD -->|"No"| POST_CONTEXT
        POST_CREATE_HIERARCHY --> POST_CONTEXT

        POST_CONTEXT[Add contextual metadata] --> POST_CHUNK_ID[Generate chunk IDs]
        POST_CHUNK_ID --> POST_LINEAGE[Record processing lineage]
    end

    subgraph EmbeddingPreparation["EMBEDDING PREPARATION"]
        POST_LINEAGE --> EMBED_ROUTE

        EMBED_ROUTE{Content type?}

        EMBED_ROUTE -->|"Dense text"| EMBED_DENSE[Dense embedding prep]
        EMBED_ROUTE -->|"Code blocks"| EMBED_CODE[Code embedding prep]
        EMBED_ROUTE -->|"Tables"| EMBED_TABLE[Table embedding prep]
        EMBED_ROUTE -->|"Mixed"| EMBED_MIXED[Mixed embedding prep]

        EMBED_DENSE --> EMBED_DENSE_STRAT[Prefix: passage context, model: standard dense]
        EMBED_CODE --> EMBED_CODE_STRAT[Prefix: code context, model: code-specialized]
        EMBED_TABLE --> EMBED_TABLE_STRAT[Linearize table + structural markers]
        EMBED_MIXED --> EMBED_MIXED_STRAT[Segment-aware embedding + late fusion]

        EMBED_DENSE_STRAT --> EMBED_CONTEXT
        EMBED_CODE_STRAT --> EMBED_CONTEXT
        EMBED_TABLE_STRAT --> EMBED_CONTEXT
        EMBED_MIXED_STRAT --> EMBED_CONTEXT

        EMBED_CONTEXT{Context window needed?}
        EMBED_CONTEXT -->|"Yes"| EMBED_ADD_CONTEXT[Prepend section title + doc summary]
        EMBED_CONTEXT -->|"No"| EMBED_SPARSE
        EMBED_ADD_CONTEXT --> EMBED_SPARSE

        EMBED_SPARSE{Sparse retrieval needed?}
        EMBED_SPARSE -->|"Yes"| EMBED_SPARSE_PREP[Generate SPLADE/BM25 tokens]
        EMBED_SPARSE -->|"No"| EMBED_FINAL
        EMBED_SPARSE_PREP --> EMBED_FINAL

        EMBED_FINAL[Embedding preparation complete] --> OUTPUT_READY([Output: Chunks + Metadata + Embedding Config])
    end

    subgraph ErrorRecovery["ERROR RECOVERY PATHS"]
        REJECT_FILE --> ERROR_LOG[Log: Unsupported format]
        REJECT_CORRUPTED --> ERROR_LOG
        REJECT_ENCRYPTED --> ERROR_LOG
        REJECT_DOCX --> ERROR_LOG
        REJECT_DOCX_PROTECTED --> ERROR_LOG

        ERROR_LOG --> ERROR_NOTIFY([Notify: Document rejected])
    end
