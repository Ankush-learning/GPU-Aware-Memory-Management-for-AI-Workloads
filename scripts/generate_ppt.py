"""Generate a 14-slide presentation (.pptx) for GPU-Aware Memory Management for AI Workloads."""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parent.parent
GRAPHS_DIR = REPO_ROOT / "results" / "graphs"
OUT_PPTX = REPO_ROOT / "docs" / "GPU_Aware_Memory_Management_Presentation.pptx"

# Color palette (clean technical light theme)
BG_COLOR = RGBColor(0xF8, 0xFA, 0xFC)       # Slate-50
NAVY = RGBColor(0x0F, 0x17, 0x2A)           # Slate-900
SLATE_700 = RGBColor(0x33, 0x41, 0x55)      # Slate-700
SLATE_500 = RGBColor(0x64, 0x74, 0x8B)      # Slate-500
BORDER = RGBColor(0xCB, 0xD5, 0xE1)         # Slate-300
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CARD_ALT = RGBColor(0xF1, 0xF5, 0xF9)       # Slate-100

TEAL = RGBColor(0x0D, 0x94, 0x88)           # Accent kicker
EMERALD = RGBColor(0x10, 0xB9, 0x81)        # Proposed GPU-Aware
EMERALD_BG = RGBColor(0xEC, 0xFD, 0xF5)
BLUE = RGBColor(0x25, 0x63, 0xEB)           # PyTorch Native
BLUE_BG = RGBColor(0xEF, 0xF6, 0xFF)
RED = RGBColor(0xEF, 0x44, 0x44)            # Naive CUDA
RED_BG = RGBColor(0xFE, 0xF2, 0xF2)
AMBER = RGBColor(0xD9, 0x77, 0x06)          # Warning / Sync
AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)
PURPLE = RGBColor(0x7C, 0x3A, 0xED)

FONT_NAME = "Segoe UI"


def set_slide_bg(slide, color=BG_COLOR):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, kicker: str, title: str, subtitle: str = "", page_num: int = 0):
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()

    # Kicker
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.22), Inches(10.5), Inches(0.28))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = kicker.upper()
    r.font.name = FONT_NAME
    r.font.size = Pt(10.5)
    r.font.bold = True
    r.font.color.rgb = TEAL

    # Title
    tb_t = slide.shapes.add_textbox(Inches(0.6), Inches(0.46), Inches(11.6), Inches(0.48))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    tf_t.margin_left = tf_t.margin_top = tf_t.margin_right = tf_t.margin_bottom = 0
    p_t = tf_t.paragraphs[0]
    r_t = p_t.add_run()
    r_t.text = title
    r_t.font.name = FONT_NAME
    r_t.font.size = Pt(24)
    r_t.font.bold = True
    r_t.font.color.rgb = NAVY

    if subtitle:
        tb_s = slide.shapes.add_textbox(Inches(0.6), Inches(0.94), Inches(12.1), Inches(0.32))
        tf_s = tb_s.text_frame
        tf_s.word_wrap = True
        tf_s.margin_left = tf_s.margin_top = tf_s.margin_right = tf_s.margin_bottom = 0
        p_s = tf_s.paragraphs[0]
        r_s = p_s.add_run()
        r_s.text = subtitle
        r_s.font.name = FONT_NAME
        r_s.font.size = Pt(12.5)
        r_s.font.color.rgb = SLATE_500

    # Footer
    if page_num > 0:
        tb_f = slide.shapes.add_textbox(Inches(0.6), Inches(7.12), Inches(12.133), Inches(0.25))
        tf_f = tb_f.text_frame
        tf_f.margin_left = tf_f.margin_top = tf_f.margin_right = tf_f.margin_bottom = 0
        p_f = tf_f.paragraphs[0]
        p_f.alignment = PP_ALIGN.RIGHT
        r_f = p_f.add_run()
        r_f.text = f"GPU-Aware Memory Management for AI Workloads  ·  Slide {page_num}"
        r_f.font.name = FONT_NAME
        r_f.font.size = Pt(9.5)
        r_f.font.color.rgb = SLATE_500


def add_card(slide, left, top, width, height, fill_color=WHITE, border_color=BORDER, radius=True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    card = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if radius:
        card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = fill_color
    if border_color is not None:
        card.line.color.rgb = border_color
        card.line.width = Pt(1)
    else:
        card.line.fill.background()
    return card


def add_bullets(slide, left, top, width, height, items, font_size=12, space_after=6, text_color=SLATE_700):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        if isinstance(item, tuple):
            lead, body = item
            r1 = p.add_run()
            r1.text = lead
            r1.font.name = FONT_NAME
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_NAME
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = text_color
        else:
            r = p.add_run()
            r.text = item
            r.font.name = FONT_NAME
            r.font.size = Pt(font_size)
            r.font.color.rgb = text_color
    return tb


def add_card_title(slide, left, top, width, title, color=NAVY, size=14):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(0.32))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = FONT_NAME
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.color.rgb = color
    return tb


def add_styled_table(slide, left, top, width, height, headers, rows, col_widths=None, font_size=10.5):
    table_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    table = table_shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Inches(cw)

    # Header
    for c_idx, h in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.name = FONT_NAME
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    # Data rows
    for r_idx, row in enumerate(rows, start=1):
        bg = WHITE if r_idx % 2 == 1 else CARD_ALT
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_NAME
            r.font.size = Pt(font_size)
            if c_idx == 0:
                r.font.bold = True
                r.font.color.rgb = NAVY
            else:
                r.font.color.rgb = SLATE_700
    return table_shape


def build_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: TITLE SLIDE
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, NAVY)

    top_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.1))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = EMERALD
    top_bar.line.fill.background()

    add_card_title(s1, 0.9, 1.45, 11.5, "C++ / CUDA SYSTEMS ENGINEERING  ·  PYTORCH INTERNALS", color=EMERALD, size=13)

    tb_title = s1.shapes.add_textbox(Inches(0.9), Inches(1.95), Inches(11.5), Inches(1.6))
    tf = tb_title.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "GPU-Aware Memory Management\nfor AI Workloads"
    r.font.name = FONT_NAME
    r.font.size = Pt(42)
    r.font.bold = True
    r.font.color.rgb = WHITE

    tb_sub = s1.shapes.add_textbox(Inches(0.9), Inches(3.8), Inches(10.8), Inches(0.9))
    tf_s = tb_sub.text_frame
    tf_s.word_wrap = True
    p_s = tf_s.paragraphs[0]
    r_s = p_s.add_run()
    r_s.text = (
        "Designing, implementing, and benchmarking a custom C++17 GPU caching allocator "
        "integrated with PyTorch via CUDAPluggableAllocator and MemPool."
    )
    r_s.font.name = FONT_NAME
    r_s.font.size = Pt(17)
    r_s.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    pills = [
        ("Repository", "Ankush-learning/GPU-Aware-Memory-Management-for-AI-Workloads"),
        ("Testbed GPU", "NVIDIA GeForce RTX 4050 Laptop GPU (6 GB GDDR6, WDDM)"),
        ("Stack", "C++17 · CMake · PyTorch 2.6.0+cu124 · CUDA 12.4"),
    ]
    for i, (k, v) in enumerate(pills):
        x = 0.9 + i * 3.95
        c = add_card(s1, x, 5.25, 3.75, 1.05, fill_color=RGBColor(0x1E, 0x29, 0x3B), border_color=RGBColor(0x33, 0x41, 0x55))
        add_card_title(s1, x + 0.2, 5.4, 3.35, k.upper(), color=EMERALD, size=10)
        add_bullets(s1, x + 0.2, 5.7, 3.35, 0.5, [v], font_size=11, text_color=WHITE)

    # =========================================================================
    # SLIDE 2: PROBLEM STATEMENT
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    set_slide_bg(s2)
    add_header(
        s2,
        "1 · Problem Statement",
        "Why Deep Learning Needs Intelligent GPU Memory Management",
        "Repeated tensor creation/destruction causes driver overhead, fragmentation, and stream hazards.",
        page_num=2,
    )

    # Left Card: What AI training puts in VRAM + Illustrative 8 GB bar
    add_card(s2, 0.6, 1.45, 5.9, 5.4)
    add_card_title(s2, 0.85, 1.65, 5.4, "What Competes for GPU VRAM During Training?", color=NAVY, size=15)
    add_bullets(
        s2, 0.85, 2.08, 5.4, 2.1,
        [
            ("• Model Parameters: ", "Weights & optimizer states (e.g., AdamW moments)"),
            ("• Forward Activations: ", "Intermediate layer outputs saved for backward pass"),
            ("• Gradients & Temp Tensors: ", "Short-lived buffers created/freed every step"),
            ("• Driver Bottleneck: ", "Raw cudaMalloc / cudaFree per tensor triggers OS/driver sync (~58–1,093 us each)"),
        ],
        font_size=12, space_after=6,
    )

    add_card_title(s2, 0.85, 4.35, 5.4, "Illustrative 8 GB GPU VRAM Snapshot (Not a GPU Measurement)", color=SLATE_500, size=11)
    segs = [("Model\n2.0 GB", 1.35, BLUE), ("Activations\n2.5 GB", 1.7, TEAL), ("Temp\n1.5 GB", 1.0, AMBER), ("Free\n2.0 GB", 1.35, RGBColor(0x94, 0xA3, 0xB8))]
    cur_x = 0.85
    for lbl, w_in, col in segs:
        box = s2.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(cur_x), Inches(4.72), Inches(w_in), Inches(0.85))
        box.fill.solid()
        box.fill.fore_color.rgb = col
        box.line.color.rgb = WHITE
        box.line.width = Pt(1.5)
        tf = box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = lbl
        r.font.name = FONT_NAME
        r.font.size = Pt(10.5)
        r.font.bold = True
        r.font.color.rgb = WHITE
        cur_x += w_in

    add_bullets(
        s2, 0.85, 5.75, 5.4, 0.9,
        [("Key Reality: ", "Capacity is not the only failure mode—alignment, fragmentation, and asynchronous stream lifetimes can all break or stall training.")],
        font_size=11.5,
    )

    # Right Card: Illustrative Fragmentation
    add_card(s2, 6.8, 1.45, 5.9, 5.4)
    add_card_title(s2, 7.05, 1.65, 5.4, "The External Fragmentation Problem", color=NAVY, size=15)
    add_bullets(
        s2, 7.05, 2.08, 5.4, 0.85,
        ["When tensors of varying sizes are allocated and freed out of order, free space splits into non-contiguous gaps:"],
        font_size=12,
    )

    # Before deletion bar
    add_card_title(s2, 7.05, 2.78, 5.4, "Before Tensors Are Deleted (8 GB Full):", color=SLATE_700, size=11)
    b_segs = [("Tensor A\n2 GB", 1.35, BLUE), ("Tensor B\n2 GB", 1.35, TEAL), ("Tensor C\n2 GB", 1.35, BLUE), ("Tensor D\n2 GB", 1.35, TEAL)]
    cx = 7.05
    for lbl, w_in, col in b_segs:
        bx = s2.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(cx), Inches(3.10), Inches(w_in), Inches(0.72))
        bx.fill.solid()
        bx.fill.fore_color.rgb = col
        bx.line.color.rgb = WHITE
        p = bx.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = lbl
        r.font.name = FONT_NAME
        r.font.size = Pt(10)
        r.font.bold = True
        r.font.color.rgb = WHITE
        cx += w_in

    # After deletion bar (A and C deleted)
    add_card_title(s2, 7.05, 4.02, 5.4, "After Deleting A & C (4 GB Total Free, Split in Two):", color=SLATE_700, size=11)
    a_segs = [("Free\n2 GB", 1.35, EMERALD), ("Tensor B\n2 GB", 1.35, TEAL), ("Free\n2 GB", 1.35, EMERALD), ("Tensor D\n2 GB", 1.35, TEAL)]
    cx = 7.05
    for lbl, w_in, col in a_segs:
        bx = s2.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(cx), Inches(4.34), Inches(w_in), Inches(0.72))
        bx.fill.solid()
        bx.fill.fore_color.rgb = col
        bx.line.color.rgb = WHITE
        p = bx.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = lbl
        r.font.name = FONT_NAME
        r.font.size = Pt(10)
        r.font.bold = True
        r.font.color.rgb = WHITE
        cx += w_in

    # Failure callout box
    add_card(s2, 7.05, 5.28, 5.4, 1.3, fill_color=RED_BG, border_color=RED)
    add_card_title(s2, 7.25, 5.40, 5.0, "New 3 GB Allocation Request -> FAILS (OOM)!", color=RED, size=13)
    add_bullets(
        s2, 7.25, 5.75, 5.0, 0.75,
        [
            "Even though 4 GB is free in total, the largest contiguous block is only 2 GB.",
            "External Fragmentation = 1 - (2 GB / 4 GB) = 50%.",
        ],
        font_size=11.5, space_after=4,
    )

    # =========================================================================
    # SLIDE 3: OBJECTIVES
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    set_slide_bg(s3)
    add_header(
        s3,
        "2 · Project Objectives",
        "Building a GPU Memory 'Parking Manager' for PyTorch",
        "Goal: Implement an alternative C++ memory-management strategy that PyTorch can use natively and benchmark honestly.",
        page_num=3,
    )

    add_card(s3, 0.6, 1.42, 12.133, 0.72, fill_color=EMERALD_BG, border_color=EMERALD)
    add_bullets(
        s3, 0.85, 1.56, 11.6, 0.5,
        [("Intuition — The Parking Lot Analogy: ", "Instead of building a new parking space every time a car arrives (cudaMalloc), reserve large lots, reuse empty spaces, split big spaces, merge adjacent empty spaces, and wait until a car finishes leaving (CUDA streams) before reusing its spot.")],
        font_size=12,
    )

    objs = [
        ("1. Memory Pooling", "Reserve large 2 MiB / 20 MiB GPU slabs once and serve tensor requests from cache.", BLUE),
        ("2. Size Bucketing", "Organize free blocks into 21 power-of-two classes (512 B to 512 MiB + overflow) for fast lookup.", TEAL),
        ("3. Block Splitting", "Divide oversized free blocks when remainder >= min_split_bytes to minimize waste.", EMERALD),
        ("4. Block Coalescing", "Merge adjacent free blocks strictly within the same cudaMalloc segment boundary.", PURPLE),
        ("5. Stream-Safe Reuse", "Use cudaEventDisableTiming to defer cross-stream reuse until GPU work finishes.", AMBER),
        ("6. Fragmentation Tracking", "Measure internal waste, external fragmentation (1 - LargestFree / TotalFree), and utilization.", BLUE),
        ("7. PyTorch Integration", "Expose use_gpu_aware_allocator() & GpuAwareMemPool via CUDAPluggableAllocator.", TEAL),
        ("8. Honest Benchmarking", "Compare against Naive CUDA and PyTorch Native across synthetic + ResNet/Transformer training.", EMERALD),
    ]
    for idx, (t, desc, col) in enumerate(objs):
        col_i = idx % 4
        row_i = idx // 4
        x = 0.6 + col_i * 3.08
        y = 2.38 + row_i * 2.3
        add_card(s3, x, y, 2.9, 2.08)
        stripe = s3.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(2.9), Inches(0.08))
        stripe.fill.solid()
        stripe.fill.fore_color.rgb = col
        stripe.line.fill.background()
        add_card_title(s3, x + 0.18, y + 0.22, 2.54, t, color=NAVY, size=13)
        add_bullets(s3, x + 0.18, y + 0.65, 2.54, 1.3, [desc], font_size=11.5)

    # =========================================================================
    # SLIDE 4: LITERATURE SURVEY
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    set_slide_bg(s4)
    add_header(
        s4,
        "3 · Literature Survey",
        "Foundational Research & Production GPU Allocators",
        "Evolution from general-purpose caching pools to DNN-aware and virtual-memory defragmentation.",
        page_num=4,
    )

    lit_headers = ["Title", "Authors / Venue", "Year", "Core Idea & Relevance to Our Project"]
    lit_rows = [
        [
            "TensorFlow: A System for Large-Scale Machine Learning",
            "Abadi et al. (USENIX OSDI)",
            "2016",
            "Introduced the BFC (Best-Fit with Coalescing) GPU allocator using power-of-two size bins, splitting, and coalescing—directly inspiring our BlockManager.",
        ],
        [
            "vDNN: Virtualized Deep Neural Networks for Scalable, Memory-Efficient Neural Network Design",
            "Rhu et al. (IEEE/ACM MICRO)",
            "2016",
            "Showed that intermediate activations dominate training VRAM and motivated workload-aware GPU memory management.",
        ],
        [
            "PyTorch: An Imperative Style, High-Performance Deep Learning Library",
            "Paszke et al. (NeurIPS)",
            "2019",
            "Established CUDACachingAllocator with small/large slabs, stream-tagged free lists, and cudaEvent-based record_stream() safety.",
        ],
        [
            "Capuchin: Tensor-based GPU Memory Management for Deep Learning",
            "Peng et al. (ACM ASPLOS)",
            "2020",
            "Demonstrated tensor-lifetime-driven dynamic eviction and recomputation to fit larger models within tight VRAM budgets.",
        ],
        [
            "GMLake: Efficient and Transparent GPU Memory Defragmentation for Large-scale DNN Training",
            "Guo et al. (ACM ASPLOS)",
            "2024",
            "Used CUDA Virtual Memory Management (cuMemMap) to stitch fragmented blocks virtually—highlighting future VMM extensions beyond slab pooling.",
        ],
    ]
    add_styled_table(s4, 0.6, 1.45, 12.133, 5.4, lit_headers, lit_rows, col_widths=[3.6, 2.1, 0.8, 5.633], font_size=11)

    # =========================================================================
    # SLIDE 5: SYSTEM MODULES (ARCHITECTURE)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    set_slide_bg(s5)
    add_header(
        s5,
        "4 · System Modules & Architecture",
        "Layered C++17 Core + Python PyTorch Bridge",
        "Python never manages memory directly—it configures and queries the compiled C++ shared library (gpu_aware_allocator.dll).",
        page_num=5,
    )

    # Left: Layered Architecture Stack
    layers = [
        ("PyTorch & User Code", "torch.Tensor, ResNet-18, Transformer  |  use_gpu_aware_allocator()", NAVY, WHITE),
        ("python/gpu_aware/ (Bridge)", "integration.py (ctypes + CUDAPluggableAllocator) · config.py · stats.py", BLUE, WHITE),
        ("allocator.cpp (C-ABI Facade)", "gpu_aware_alloc / free · Naive Baseline A · per-device pool dispatch", TEAL, WHITE),
        ("memory_pool.cpp (Pool & Streams)", "2 MiB / 20 MiB slabs · cudaEventDisableTiming queue · OOM recovery", EMERALD, WHITE),
        ("block_manager.cpp + size_buckets.cpp", "21 size buckets (512 B align) · split/coalesce · fragmentation.cpp", RGBColor(0x04, 0x78, 0x57), WHITE),
        ("cuda_runtime_loader.cpp -> GPU", "Dynamic bind to PyTorch's cudart64_12.dll -> NVIDIA RTX 4050 VRAM", RGBColor(0x33, 0x41, 0x55), WHITE),
    ]
    for i, (t, sub, bg_c, fg_c) in enumerate(layers):
        y = 1.45 + i * 0.90
        card = add_card(s5, 0.6, y, 5.8, 0.78, fill_color=bg_c, border_color=None)
        add_card_title(s5, 0.8, y + 0.10, 5.4, t, color=fg_c, size=12.5)
        add_bullets(s5, 0.8, y + 0.40, 5.4, 0.32, [sub], font_size=10, text_color=RGBColor(0xE2, 0xE8, 0xF0))

    # Right: Repository Folder Map
    mod_headers = ["Folder", "Role in the System"]
    mod_rows = [
        ["allocator/", "C++17 core: BlockManager, SizeBuckets, DeviceMemoryPool, C-ABI, CMakeLists.txt"],
        ["python/gpu_aware/", "Installable Python package bridging ctypes DLL to CUDAPluggableAllocator & MemPool"],
        ["models/", "Controlled ResNet-18/50 and SmallTransformerLM PyTorch workloads"],
        ["benchmarks/", "5 isolated benchmark suites comparing Naive CUDA, PyTorch Native, and GPU-Aware"],
        ["tests/", "C++ unit tests, real-GPU pool/ABI tests, and PyTorch integration tests"],
        ["scripts/", "build_native.py (CMake), validate_environment.py, generate_graphs.py"],
        ["examples/ & docs/", "basic_usage.py demo, ENVIRONMENT_REPORT.md, PACKAGING_AND_USAGE.md"],
        ["results/", "Raw JSONs, processed CSVs, and 7 publication-quality comparison graphs"],
    ]
    add_styled_table(s5, 6.65, 1.45, 6.08, 5.38, mod_headers, mod_rows, col_widths=[1.78, 4.30], font_size=10.5)

    # =========================================================================
    # SLIDE 6: HOW DATA FLOWS (ALLOCATION TRACE)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    set_slide_bg(s6)
    add_header(
        s6,
        "4 · System Architecture (Data Flow)",
        "End-to-End Lifecycle of a 64 KB PyTorch Tensor Allocation",
        "How an ordinary torch.empty() call flows through C++, avoids cudaMalloc, and stays stream-safe.",
        page_num=6,
    )

    steps = [
        ("1. PyTorch", "Tensor op requests 64 KB on CUDA", NAVY),
        ("2. C-ABI", "gpu_aware_alloc(65536, dev, stream)", BLUE),
        ("3. Pool", "DeviceMemoryPool polls ready events", TEAL),
        ("4. Buckets", "Align (512 B) & search 21 free lists", EMERALD),
        ("5. Split", "Split larger block if rem >= min_split", PURPLE),
        ("6. GPU", "Return device ptr (or cudaMalloc 2 MB)", AMBER),
    ]
    for i, (st_title, st_desc, col) in enumerate(steps):
        x = 0.6 + i * 2.05
        add_card(s6, x, 1.50, 1.88, 1.45, fill_color=WHITE, border_color=col)
        hdr = s6.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.50), Inches(1.88), Inches(0.36))
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = col
        hdr.line.fill.background()
        p = hdr.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = st_title
        r.font.name = FONT_NAME
        r.font.size = Pt(11.5)
        r.font.bold = True
        r.font.color.rgb = WHITE
        add_bullets(s6, x + 0.12, 1.98, 1.64, 0.85, [st_desc], font_size=10.5)

        if i < len(steps) - 1:
            arr = s6.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 1.90), Inches(2.08), Inches(0.13), Inches(0.22))
            arr.fill.solid()
            arr.fill.fore_color.rgb = SLATE_500
            arr.line.fill.background()

    # 4 Deep-Dive Mechanism Cards
    mechs = [
        ("Block Splitting & Coalescing",
         [("Splitting: ", "A 1 MiB free block serving 256 KiB splits into [256 KiB Allocated | 768 KiB Free]."),
          ("Segment-Bounded Coalescing: ", "Adjacent free blocks merge ONLY within the same cudaMalloc segment_id; post-coalesce double-frees are caught via previously_freed_ptrs_.")],
         0.6, 3.25),
        ("CUDA Stream Safety",
         [("Same-Stream Fast Path: ", "Returns immediately to stream-tagged free list with zero sync."),
          ("Cross-Stream Protection: ", "record_stream() or cross-stream frees defer coalescing behind pooled cudaEventDisableTiming events until GPU kernels finish.")],
         6.8, 3.25),
        ("Fragmentation Metrics",
         [("Internal Frag: ", "Allocated (aligned) minus requested bytes (kept tiny by 512 B alignment)."),
          ("External Frag: ", "1 - (Largest Free Block / Total Free Memory), explicitly guarded to 0.0 when Total Free == 0.")],
         0.6, 5.10),
        ("Multi-Stage OOM Recovery",
         [("Stage 1–2: ", "Synchronize pending stream events and neutralize cross-stream blocks."),
          ("Stage 3–4: ", "cudaFree idle cached segments, then fall back to exact-size cudaMalloc before reporting OOM.")],
         6.8, 5.10),
    ]
    for title, bullets, x, y in mechs:
        add_card(s6, x, y, 5.9, 1.65)
        add_card_title(s6, x + 0.2, y + 0.15, 5.5, title, color=NAVY, size=13)
        add_bullets(s6, x + 0.2, y + 0.52, 5.5, 1.05, bullets, font_size=11, space_after=5)

    # =========================================================================
    # SLIDE 7: TOOLS AND TECHNOLOGIES
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    set_slide_bg(s7)
    add_header(
        s7,
        "5 · Tools & Technologies",
        "Systems Toolchain, CUDA Runtime & Python Stack",
        "Built with portable C++17 and dynamic runtime binding—no standalone CUDA Toolkit installation required.",
        page_num=7,
    )

    tech_cards = [
        ("Core C++ & Build System", BLUE, [
            ("• C++17: ", "RAII smart pointers, std::mutex, std::set, std::atomic"),
            ("• CMake 4.2.0: ", "Cross-platform build & CTest orchestration"),
            ("• 64-bit MinGW-w64 (GCC 8.1): ", "Statically linked DLL (-static -static-libgcc -static-libstdc++) with zero external MinGW runtime deps"),
        ]),
        ("GPU & CUDA Runtime Binding", TEAL, [
            ("• NVIDIA Driver 591.74: ", "WDDM model, Ada Lovelace sm_89"),
            ("• Dynamic Loader: ", "Attaches to PyTorch's cudart64_12.dll via GetModuleHandleA / dlopen"),
            ("• CUDA Runtime APIs: ", "cudaMalloc, cudaFree, cudaMemGetInfo, cudaEvent*, cudaStream*"),
        ]),
        ("PyTorch Integration Layer", EMERALD, [
            ("• Python 3.10.6 & ctypes: ", "Zero-copy C-ABI bridge & POD stats"),
            ("• PyTorch 2.6.0+cu124: ", "CUDAPluggableAllocator & MemPool"),
            ("• Packaging: ", "setuptools, pyproject.toml, setup.py, scripts/build_native.py"),
        ]),
        ("Benchmarking, Models & QA", PURPLE, [
            ("• AI Workloads: ", "torchvision 0.21.0 (ResNet-18) & custom SmallTransformerLM"),
            ("• Analysis: ", "NumPy 2.2.6 & Matplotlib 3.10.9 (300 DPI PNGs)"),
            ("• Testing: ", "CTest C++ suites (3/3) + Python unittest suite (8/8)"),
        ]),
    ]
    for idx, (t, col, items) in enumerate(tech_cards):
        x = 0.6 + (idx % 2) * 6.2
        y = 1.48 + (idx // 2) * 2.75
        add_card(s7, x, y, 5.93, 2.52)
        bar = s7.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.1), Inches(2.52))
        bar.fill.solid()
        bar.fill.fore_color.rgb = col
        bar.line.fill.background()
        add_card_title(s7, x + 0.25, y + 0.18, 5.5, t, color=NAVY, size=14.5)
        add_bullets(s7, x + 0.25, y + 0.62, 5.5, 1.75, items, font_size=11.5, space_after=7)

    # =========================================================================
    # SLIDE 8: IMPLEMENTATION STATUS
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    set_slide_bg(s8)
    add_header(
        s8,
        "6 · Implementation Status",
        "All 7 Milestones Completed, Tested & Pushed to GitHub",
        "Every core allocator invariant, CUDA integration path, PyTorch training loop, and benchmark is verified on real hardware.",
        page_num=8,
    )

    m_headers = ["Milestone", "Deliverables Completed", "Verification Evidence", "Status"]
    m_rows = [
        ["M1: Environment & ABI", "validate_environment.py, CudaRuntime loader, ABI smoke DLL", "PyTorch matmul+ReLU parity (max_diff 4.58e-5)", "COMPLETE"],
        ["M2: Allocator Core", "SizeBuckets, BlockManager (split/coalesce), FragmentationTracker", "10/10 C++ unit tests passed (CTest 0.02s)", "COMPLETE"],
        ["M3: CUDA Integration", "DeviceMemoryPool, event retirement, OOM recovery, C-ABI", "5/5 pool + 2/2 C-ABI GPU tests passed (CTest)", "COMPLETE"],
        ["M4: PyTorch Bridge", "gpu_aware package, ResNet-18, SmallTransformerLM", "8/8 PyTorch integration tests passed (7.0s)", "COMPLETE"],
        ["M5: Benchmarking", "5 benchmark suites across Naive, Native, GPU-Aware", "All raw JSON & processed CSVs generated", "COMPLETE"],
        ["M6: Packaging", "setup.py, pyproject.toml, build_native.py, basic_usage.py", "Standalone import from %TEMP% & demo pass", "COMPLETE"],
        ["M7: Final Report", "7 comparison graphs (300 DPI) & technical README.md", "Committed & pushed to GitHub (8649920)", "COMPLETE"],
    ]
    add_styled_table(s8, 0.6, 1.45, 12.133, 4.15, m_headers, m_rows, col_widths=[2.1, 4.7, 3.933, 1.4], font_size=10.5)

    # Bottom Engineering Finding Callout
    add_card(s8, 0.6, 5.78, 12.133, 1.15, fill_color=AMBER_BG, border_color=AMBER)
    add_card_title(s8, 0.82, 5.88, 11.7, "Important PyTorch 2.6.0 Empirical Finding (use_gpu_aware_allocator vs. MemPool)", color=AMBER, size=12.5)
    add_bullets(
        s8, 0.82, 6.20, 11.7, 0.65,
        [
            "• Global replacement (use_gpu_aware_allocator) is rock-solid across full ResNet-18 & Transformer training.",
            "• Selective torch.cuda.MemPool(allocator=...) works for single-segment scopes, but PyTorch 2.6.0's CUDAPluggableAllocator::raw_delete aborts inside ~MemPool() on multi-segment pools.",
        ],
        font_size=11, space_after=3,
    )

    # =========================================================================
    # SLIDE 9: EXPERIMENTAL SETUP
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    set_slide_bg(s9)
    add_header(
        s9,
        "7 · Experimental Setup",
        "Controlled Hardware Testbed & 3-Allocator Evaluation Protocol",
        "All three allocators execute identical workloads in isolated subprocesses for clean CUDA contexts.",
        page_num=9,
    )

    # Left: Hardware & Software Table
    add_card(s9, 0.6, 1.45, 5.7, 5.35)
    add_card_title(s9, 0.85, 1.65, 5.2, "Hardware & Software Testbed", color=NAVY, size=14.5)
    hw_headers = ["Specification", "Measured Value"]
    hw_rows = [
        ["GPU", "NVIDIA GeForce RTX 4050 Laptop GPU"],
        ["Architecture / SMs", "Ada Lovelace (sm_89, CC 8.9) · 20 SMs"],
        ["VRAM & Bus", "6,141 MiB GDDR6 (Windows 10 WDDM)"],
        ["Driver / CUDA", "Driver 591.74 · PyTorch CUDA 12.4 (cudart64_12)"],
        ["Python / PyTorch", "Python 3.10.6 · PyTorch 2.6.0+cu124 · cuDNN 90100"],
        ["C++ Compiler", "x86_64-w64-mingw32-g++ 8.1.0 (Release)"],
    ]
    add_styled_table(s9, 0.85, 2.08, 5.2, 3.6, hw_headers, hw_rows, col_widths=[1.8, 3.4], font_size=10.5)
    add_bullets(
        s9, 0.85, 5.85, 5.2, 0.8,
        [("Note: ", "Training benchmarks use synthetic tensors to isolate memory-management overhead, not dataset accuracy.")],
        font_size=10.5,
    )

    # Right: Baselines & 5 Experiments
    add_card(s9, 6.55, 1.45, 6.18, 5.35)
    add_card_title(s9, 6.8, 1.65, 5.7, "3 Compared Allocators & 5 Controlled Benchmarks", color=NAVY, size=14.5)
    add_bullets(
        s9, 6.8, 2.08, 5.7, 4.5,
        [
            ("Baseline A (naive_cuda): ", "Direct cudaMalloc / cudaFree with zero caching or pooling."),
            ("Baseline B (pytorch_native): ", "PyTorch's default CUDACachingAllocator."),
            ("Proposed C (gpu_aware): ", "Our C++ pool (512 B align, splitting, coalescing, stream events)."),
            ("Exp 1 — Allocation Overhead: ", "4 KiB–32 MiB, 240 ops/size (perf_counter_ns, GC off)."),
            ("Exp 2 — Fragmentation: ", "5 patterns (small, mixed, random, checkerboard, 360-step churn)."),
            ("Exp 3 — Memory Reuse: ", "100-step fixed & mixed cycles measuring cache hit rate."),
            ("Exp 4 — Concurrent Streams: ", "1, 2, 4 streams with variable sizes & record_stream handoffs."),
            ("Exp 5 — Real AI Training: ", "ResNet-18 (BS=32, 224x224) & Transformer (BS=16, seq=128), FP32, AdamW, 30 CUDA-Event timed steps (3 trials x 10 steps)."),
        ],
        font_size=11.2, space_after=6,
    )

    # =========================================================================
    # SLIDE 10: RESULT ANALYSIS — ALLOCATION LATENCY & FREQUENCY
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    set_slide_bg(s10)
    add_header(
        s10,
        "8 · Result Analysis (Experiments 1 & 3)",
        "Allocation Latency & CUDA Driver Allocation Frequency",
        "Pooling cuts allocation latency by 26x–73x and reduces cudaMalloc calls by >98% compared to Naive CUDA.",
        page_num=10,
    )

    s10.shapes.add_picture(str(GRAPHS_DIR / "01_allocation_latency.png"), Inches(0.6), Inches(1.42), width=Inches(6.0))
    s10.shapes.add_picture(str(GRAPHS_DIR / "06_cuda_allocation_frequency.png"), Inches(6.75), Inches(1.42), width=Inches(6.0))

    add_card(s10, 0.6, 5.15, 12.133, 1.8)
    add_card_title(s10, 0.85, 5.28, 11.6, "Key Takeaways from Experiments 1 & 3", color=NAVY, size=13.5)
    add_bullets(
        s10, 0.85, 5.62, 11.6, 1.25,
        [
            ("• Massive Speedup vs. Naive CUDA: ", "Naive cudaMalloc takes 58.5–136.0 us (and cudaFree 182.8–1,092.9 us); GPU-Aware takes 1.87–2.25 us alloc and 0.49–0.92 us free."),
            ("• Parity with PyTorch Native: ", "GPU-Aware matches PyTorch Native on allocation (even edging ahead at 32 MiB: 1.87 us vs. 2.32 us); PyTorch Native is ~0.25–0.4 us faster on small frees due to zero CUDAPluggableAllocator wrapper indirection."),
            ("• 98.1%–99.7% Cache Hit Rate: ", "Over 100 reuse steps, both pooled allocators issue only 1–2 cudaMalloc calls vs. 102–105 in Naive CUDA."),
        ],
        font_size=11, space_after=4,
    )

    # =========================================================================
    # SLIDE 11: RESULT ANALYSIS — FRAGMENTATION
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    set_slide_bg(s11)
    add_header(
        s11,
        "8 · Result Analysis (Experiment 2)",
        "Internal & External Fragmentation Across 5 Allocation Patterns",
        "512 B alignment cuts internal fragmentation by >100x on random/churn workloads and lowers long-running reserved VRAM.",
        page_num=11,
    )

    s11.shapes.add_picture(str(GRAPHS_DIR / "04_internal_fragmentation.png"), Inches(0.6), Inches(1.45), width=Inches(5.9))
    s11.shapes.add_picture(str(GRAPHS_DIR / "05_external_fragmentation.png"), Inches(6.65), Inches(1.45), width=Inches(6.1))

    add_card(s11, 0.6, 5.15, 12.133, 1.8)
    add_card_title(s11, 0.85, 5.28, 11.6, "Key Takeaways from Experiment 2", color=NAVY, size=13.5)
    add_bullets(
        s11, 0.85, 5.62, 11.6, 1.25,
        [
            ("• Near-Zero Internal Fragmentation: ", "On random_sizes and long_running_sequence, GPU-Aware's 512 B alignment yields 0.01%–0.02% internal waste vs. PyTorch Native's 2.85%–3.93% (from power-of-2 bin rounding)."),
            ("• Sustained Churn Efficiency: ", "In long_running_sequence (360 mixed steps), GPU-Aware reserves 102 MiB vs. PyTorch Native's 114 MiB and achieves lower external fragmentation (67.6% vs. 72.4%)."),
            ("• Trade-off on Pure Randomness: ", "In random_sizes, PyTorch Native reserves slightly less total pool memory (310 MiB vs. 322 MiB) due to its segregated size-bin rounding."),
        ],
        font_size=11, space_after=4,
    )

    # =========================================================================
    # SLIDE 12: RESULT ANALYSIS — REAL AI MODEL TRAINING
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    set_slide_bg(s12)
    add_header(
        s12,
        "8 · Result Analysis (Experiment 5)",
        "End-to-End PyTorch Training: ResNet-18 & SmallTransformerLM",
        "2.66x–4.62x faster than Naive CUDA and within 0.25% of PyTorch Native step time—with fewer cudaMallocs and lower peak VRAM.",
        page_num=12,
    )

    s12.shapes.add_picture(str(GRAPHS_DIR / "02_training_step_time.png"), Inches(0.6), Inches(1.45), width=Inches(5.85))
    s12.shapes.add_picture(str(GRAPHS_DIR / "03_peak_memory_consumption.png"), Inches(6.6), Inches(1.45), width=Inches(6.15))

    add_card(s12, 0.6, 5.15, 12.133, 1.8)
    add_card_title(s12, 0.85, 5.28, 11.6, "Measured Training Performance (30 Timed Steps, CUDA Events, AdamW)", color=NAVY, size=13.5)
    add_bullets(
        s12, 0.85, 5.62, 11.6, 1.25,
        [
            ("• ResNet-18 (BS=32): ", "GPU-Aware = 75.72 +/- 0.28 ms/step (422.6 samples/s) vs. PyTorch Native = 75.61 +/- 0.35 ms (423.2 samples/s) vs. Naive CUDA = 201.24 ms (159.1 samples/s)."),
            ("• SmallTransformerLM (BS=16): ", "GPU-Aware = 22.43 +/- 0.27 ms/step (713.4 samples/s) vs. PyTorch Native = 22.38 +/- 0.34 ms vs. Naive CUDA = 103.57 ms (4.62x speedup over Naive)."),
            ("• Fewer Driver Calls & Lower Peak VRAM: ", "GPU-Aware cuts cudaMalloc calls by 22.6% on ResNet-18 (37.7 vs. 48.7) and 68.9% on Transformer (14.0 vs. 45.0), saving 40 MiB peak reserved VRAM on Transformer (540 MiB vs. 580 MiB)."),
        ],
        font_size=11, space_after=4,
    )

    # =========================================================================
    # SLIDE 13: RESULT ANALYSIS — CONCURRENT STREAMS & HONEST TRADE-OFFS
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    set_slide_bg(s13)
    add_header(
        s13,
        "8 · Result Analysis (Experiment 4 & Honest Comparison)",
        "Concurrent Multi-Stream Throughput & Where Each Allocator Wins",
        "Evaluating 1, 2, and 4 concurrent CUDA streams plus an objective summary of strengths and weaknesses.",
        page_num=13,
    )

    s13.shapes.add_picture(str(GRAPHS_DIR / "07_throughput_comparison.png"), Inches(0.6), Inches(1.45), width=Inches(6.55))

    add_card(s13, 7.35, 1.45, 5.38, 2.55, fill_color=EMERALD_BG, border_color=EMERALD)
    add_card_title(s13, 7.55, 1.60, 4.98, "Where GPU-Aware Performs Better", color=RGBColor(0x06, 0x5F, 0x46), size=13.5)
    add_bullets(
        s13, 7.55, 1.98, 4.98, 1.9,
        [
            ("• 4-Stream Throughput: ", "7,200.1 ops/s (17.80 +/- 0.80 ms) vs. PyTorch Native 6,343.0 ops/s (21.59 +/- 7.13 ms) vs. Naive 1,846.5 ops/s."),
            ("• Internal Frag & Driver Calls: ", "0.01%–0.02% internal waste and 22.6%–68.9% fewer cudaMalloc calls in AI training."),
            ("• Transformer Peak VRAM: ", "40 MiB lower peak reserved memory (540 vs. 580 MiB)."),
        ],
        font_size=10.8, space_after=5,
    )

    add_card(s13, 7.35, 4.18, 5.38, 2.65, fill_color=BLUE_BG, border_color=BLUE)
    add_card_title(s13, 7.55, 4.33, 4.98, "Where PyTorch Native Performs Better", color=BLUE, size=13.5)
    add_bullets(
        s13, 7.55, 4.71, 4.98, 2.0,
        [
            ("• Micro-Free Overhead: ", "0.46–0.50 us free vs. 0.63–0.92 us on GPU-Aware (due to PyTorch's CUDAPluggableAllocator mutex + map indirection)."),
            ("• Single-Thread Step Edge: ", "0.15%–0.25% faster raw step time on ResNet-18 (75.61 vs. 75.72 ms) and Transformer (22.38 vs. 22.43 ms)."),
            ("• Pure Random Footprint: ", "310 MiB vs. 322 MiB reserved in random_sizes."),
        ],
        font_size=10.8, space_after=5,
    )

    # =========================================================================
    # SLIDE 14: CONCLUSION & FUTURE WORK
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    set_slide_bg(s14)
    add_header(
        s14,
        "9 · Conclusion & Future Work",
        "Key Takeaways, Limitations & Roadmap",
        "A reproducible, installable custom GPU memory allocator backed by real C++/CUDA measurements.",
        page_num=14,
    )

    add_card(s14, 0.6, 1.48, 3.85, 5.35, fill_color=WHITE, border_color=EMERALD)
    add_card_title(s14, 0.82, 1.68, 3.4, "What We Built & Proved", color=RGBColor(0x06, 0x5F, 0x46), size=14.5)
    add_bullets(
        s14, 0.82, 2.12, 3.4, 4.5,
        [
            ("• Real C++17 GPU Allocator: ", "Size-bucketed pool, splitting, segment-bounded coalescing, and OOM recovery."),
            ("• Stream-Safe Reuse: ", "Event-deferred retirement verified across multi-threaded CUDA streams."),
            ("• End-to-End PyTorch Parity: ", "2.66x–4.62x faster than Naive CUDA; matches PyTorch Native training speed while cutting cudaMallocs and internal fragmentation."),
        ],
        font_size=11.5, space_after=10,
    )

    add_card(s14, 4.74, 1.48, 3.85, 5.35, fill_color=WHITE, border_color=AMBER)
    add_card_title(s14, 4.96, 1.68, 3.4, "Current Limitations", color=AMBER, size=14.5)
    add_bullets(
        s14, 4.96, 2.12, 3.4, 4.5,
        [
            ("• Wrapper Indirection: ", "CUDAPluggableAllocator adds an outer mutex and map lookup on every alloc/free."),
            ("• Explicit record_stream: ", "PyTorch's Python pluggable API does not forward C++ recordStream() automatically."),
            ("• PyTorch 2.6 MemPool Bug: ", "Multi-segment MemPool teardown triggers an upstream TORCH_CHECK in raw_delete."),
        ],
        font_size=11.5, space_after=10,
    )

    add_card(s14, 8.88, 1.48, 3.85, 5.35, fill_color=WHITE, border_color=BLUE)
    add_card_title(s14, 9.10, 1.68, 3.4, "Future Improvements", color=BLUE, size=14.5)
    add_bullets(
        s14, 9.10, 2.12, 3.4, 4.5,
        [
            ("• CUDA VMM Stitching: ", "Adopt cuMemCreate / cuMemMap expandable segments to eliminate cross-slab external fragmentation."),
            ("• Direct C++ Extension: ", "Subclass c10::cuda::CUDACachingAllocator via pybind11 to remove wrapper overhead."),
            ("• Graph & Mixed-Precision: ", "Benchmark FP16/BF16 AMP and CUDA Graphs under memory pressure."),
        ],
        font_size=11.5, space_after=10,
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Generated presentation ({len(prs.slides)} slides): {OUT_PPTX}")


if __name__ == "__main__":
    build_presentation()
