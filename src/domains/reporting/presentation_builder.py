"""Tier 5 Presentation Renderer: Animated NCAT Final Slide Deck (.pptx) & Spoken HTML Presenter Guide."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from src.domains.reporting.ieee_pdf_renderer import IeeeReportCompiler
from src.domains.reporting.showcase_state_model import InteractiveShowcaseStateModel

# NCAT Aggie Navy & Gold + Clean Academic Neutral Palette
NAVY = RGBColor(0x00, 0x33, 0x66)
GOLD = RGBColor(0xFD, 0xB9, 0x27)
SLATE_900 = RGBColor(0x0F, 0x17, 0x2A)
SLATE_700 = RGBColor(0x33, 0x41, 0x55)
SLATE_500 = RGBColor(0x64, 0x74, 0x8B)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
EMERALD = RGBColor(0x04, 0x78, 0x57)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INDIGO = RGBColor(0x37, 0x30, 0xA3)

P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"


class PresentationBuilder:
    """
    Compiles the final Course 851 presentation from `FinalPresentationSample.pptx` with:
      - Zero source code snippets (visuals, diagrams, tables, and concise key takeaways only)
      - Native OOXML click-by-click entrance animations (one bullet revealed per click)
      - Companion natural spoken-voice HTML Teleprompter & Presenter Guide (`final-presentation-script.html`)
    """

    @staticmethod
    def _render_midterm_vs_final_progress_chart(out_path: Path) -> Path:
        """Generates a 300-DPI visual progression diagram contrasting Mid-Term (M1) vs. Final (M5)."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.1), dpi=300)

        # Panel A: Capability & Rigor Expansion Scorecard
        metrics = [
            "Automated\nAnchor Gates",
            "Domain Test\nCoverage (%)",
            "Feature\nModalities",
            "Jungian / BIS-BAS\nTargets",
            "Completed\nUser Stories",
        ]
        midterm_vals = [10, 86, 2, 1, 7]
        final_vals = [25, 91.4, 5, 5, 16]
        # Normalize each axis to 100% of final value for crisp visual bar comparison, annotating exact numbers
        y = np.arange(len(metrics))
        h = 0.36
        m_pct = [100.0 * m / f for m, f in zip(midterm_vals, final_vals)]
        f_pct = [100.0] * len(metrics)

        ax1.barh(y + h / 2, m_pct, height=h, color="#94A3B8", label="Mid-Term Baseline (M1)")
        ax1.barh(y - h / 2, f_pct, height=h, color="#003366", label="Final Release (M2–M5)")

        for idx, (m_raw, f_raw, mp) in enumerate(zip(midterm_vals, final_vals, m_pct)):
            ax1.text(mp + 2, idx + h / 2, f"{m_raw}", va="center", fontsize=7.5, color="#475569", fontweight="bold")
            ax1.text(102, idx - h / 2, f"{f_raw}", va="center", fontsize=8.0, color="#003366", fontweight="bold")

        ax1.set_yticks(y)
        ax1.set_yticklabels(metrics, fontsize=8.0, fontweight="bold")
        ax1.set_xlim(0, 122)
        ax1.set_xlabel("Relative Expansion (% of Final System)", fontsize=8.0)
        ax1.set_title("(a) Quantitative Progress Beyond Mid-Term", fontsize=9.0, fontweight="bold", color="#003366")
        ax1.legend(loc="lower right", fontsize=7.2, frameon=True)
        ax1.grid(True, axis="x", linestyle=":", alpha=0.5)
        ax1.invert_yaxis()

        # Panel B: Visual Milestone Timeline Roadmap (M1 -> M5)
        ax2.set_xlim(0, 100)
        ax2.set_ylim(0, 100)
        ax2.axis("off")
        ax2.set_title("(b) Engineering Evolution Across 5 Milestones", fontsize=9.0, fontweight="bold", color="#003366")

        milestones = [
            (82, "#E2E8F0", "#475569", "M1 (Mid-Term)", "36-Subj Synthetic Baseline • Broadcast FIR • Identity SPD • 10 Gates"),
            (63, "#DBEAFE", "#1D4ED8", "M2 (Real BIDS)", "Allowlisted ds000221 Parser • VEOG + ASR (>20 dB) • 1/f Aperiodic PSD"),
            (44, "#D1FAE5", "#047857", "M3 (Manifold)", "Docker Spark Edge + REST • Fold Fréchet Mean (0.0 Leak) • Microstates A–D"),
            (25, "#FEF3C7", "#B45309", "M4 (Dual Engine)", "Nested Multi-Trait CV (E/I, T/F, N/S, BIS/BAS) • Pure-Rust Parity (<=1e-5)"),
            (6,  "#EDE9FE", "#4338CA", "M5 (Final Proof)", "5-Modality Ablations • 1,000x Subject Perm. (Holm) • Interactive Showcase"),
        ]
        for y0, bg, fg, tag, desc in milestones:
            box = mpatches.FancyBboxPatch(
                (2, y0), 96, 14, boxstyle="round,pad=0.3,rounding_size=2.0",
                facecolor=bg, edgecolor=fg, linewidth=1.2
            )
            ax2.add_patch(box)
            ax2.text(5, y0 + 7.2, tag, va="center", ha="left", fontsize=7.6, fontweight="bold", color=fg)
            ax2.text(30, y0 + 7.2, desc, va="center", ha="left", fontsize=6.6, color="#0F172A")

        fig.tight_layout(pad=0.5)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path

    @staticmethod
    def _clear_existing_slides(prs: Presentation) -> None:
        """Removes template sample slides while preserving the NCAT Slide Master & Layouts."""
        sld_id_lst = prs.slides._sldIdLst
        for sld_id in list(sld_id_lst):
            r_id = sld_id.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
            if r_id:
                prs.part.drop_rel(r_id)
            sld_id_lst.remove(sld_id)

    @staticmethod
    def _add_click_bullet_animations(slide, shape_id: int, num_paragraphs: int) -> None:
        """
        Attaches native OOXML `<p:timing>` click-by-click Fade entrance animations so each
        bullet paragraph (`0..num_paragraphs-1`) appears one at a time on click.
        """
        if num_paragraphs <= 0:
            return

        # Remove any existing timing block on the slide
        sld_el = slide._element
        for old_timing in sld_el.findall(f"{{{P_NS}}}timing"):
            sld_el.remove(old_timing)

        next_id = 1

        def alloc_id() -> str:
            nonlocal next_id
            val = str(next_id)
            next_id += 1
            return val

        root_id = alloc_id()
        seq_id = alloc_id()

        effect_blocks: list[str] = []
        for p_idx in range(num_paragraphs):
            outer_par_id = alloc_id()
            click_par_id = alloc_id()
            eff_par_id = alloc_id()
            set_id = alloc_id()
            fade_id = alloc_id()
            effect_blocks.append(
                f"""
                <p:par>
                  <p:cTn id="{outer_par_id}" fill="hold">
                    <p:stCondLst><p:cond delay="0"/></p:stCondLst>
                    <p:childTnLst>
                      <p:par>
                        <p:cTn id="{click_par_id}" presetID="10" presetClass="entr" presetSubtype="0" fill="hold" grpId="0" nodeType="clickEffect">
                          <p:stCondLst><p:cond delay="0"/></p:stCondLst>
                          <p:childTnLst>
                            <p:par>
                              <p:cTn id="{eff_par_id}" fill="hold">
                                <p:stCondLst><p:cond delay="0"/></p:stCondLst>
                                <p:childTnLst>
                                  <p:set>
                                    <p:cBhvr>
                                      <p:cTn id="{set_id}" dur="1" fill="hold">
                                        <p:stCondLst><p:cond delay="0"/></p:stCondLst>
                                      </p:cTn>
                                      <p:tgtEl>
                                        <p:spTgt spid="{shape_id}">
                                          <p:txEl><p:pRg st="{p_idx}" end="{p_idx}"/></p:txEl>
                                        </p:spTgt>
                                      </p:tgtEl>
                                      <p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst>
                                    </p:cBhvr>
                                    <p:to><p:strVal val="visible"/></p:to>
                                  </p:set>
                                  <p:animEffect transition="in" filter="fade">
                                    <p:cBhvr>
                                      <p:cTn id="{fade_id}" dur="350"/>
                                      <p:tgtEl>
                                        <p:spTgt spid="{shape_id}">
                                          <p:txEl><p:pRg st="{p_idx}" end="{p_idx}"/></p:txEl>
                                        </p:spTgt>
                                      </p:tgtEl>
                                    </p:cBhvr>
                                  </p:animEffect>
                                </p:childTnLst>
                              </p:cTn>
                            </p:par>
                          </p:childTnLst>
                        </p:cTn>
                      </p:par>
                    </p:childTnLst>
                  </p:cTn>
                </p:par>
                """
            )

        timing_xml = f"""
        <p:timing xmlns:p="{P_NS}" xmlns:a="{A_NS}">
          <p:tnLst>
            <p:par>
              <p:cTn id="{root_id}" dur="indefinite" restart="never" nodeType="tmRoot">
                <p:childTnLst>
                  <p:seq concurrent="1" nextAc="seek">
                    <p:cTn id="{seq_id}" dur="indefinite" nodeType="mainSeq">
                      <p:childTnLst>
                        {''.join(effect_blocks)}
                      </p:childTnLst>
                    </p:cTn>
                    <p:prevCondLst>
                      <p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond>
                    </p:prevCondLst>
                    <p:nextCondLst>
                      <p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond>
                    </p:nextCondLst>
                  </p:seq>
                </p:childTnLst>
              </p:cTn>
            </p:par>
          </p:tnLst>
        </p:timing>
        """
        sld_el.append(etree.fromstring(timing_xml.encode("utf-8")))

    @staticmethod
    def _style_slide_chrome(slide, slide_num: int, total_slides: int, title_text: str, subtitle_tag: str) -> None:
        """Applies clean NCAT navy/gold header bar, crisp title, and footer with slide numbering."""
        # Top thin NCAT Gold accent bar
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.11))
        bar.fill.solid()
        bar.fill.fore_color.rgb = GOLD
        bar.line.fill.background()

        # Navy Header Banner
        hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.11), Inches(13.333), Inches(1.02))
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = NAVY
        hdr.line.fill.background()

        # Section pill tag
        tb_tag = slide.shapes.add_textbox(Inches(0.55), Inches(0.16), Inches(9.5), Inches(0.28))
        p_tag = tb_tag.text_frame.paragraphs[0]
        r_tag = p_tag.add_run()
        r_tag.text = subtitle_tag.upper()
        r_tag.font.size = Pt(10)
        r_tag.font.bold = True
        r_tag.font.color.rgb = GOLD

        # Slide Title
        tb_title = slide.shapes.add_textbox(Inches(0.55), Inches(0.42), Inches(11.6), Inches(0.62))
        p_t = tb_title.text_frame.paragraphs[0]
        r_t = p_t.add_run()
        r_t.text = title_text
        r_t.font.size = Pt(24)
        r_t.font.bold = True
        r_t.font.color.rgb = WHITE

        # Subtle NCAT Badge top-right
        tb_ncat = slide.shapes.add_textbox(Inches(11.35), Inches(0.28), Inches(1.55), Inches(0.55))
        p_n = tb_ncat.text_frame.paragraphs[0]
        p_n.alignment = PP_ALIGN.RIGHT
        r_n = p_n.add_run()
        r_n.text = "NCAT • COMP 851"
        r_n.font.size = Pt(10)
        r_n.font.bold = True
        r_n.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

        # Clean Footer
        tb_foot = slide.shapes.add_textbox(Inches(0.55), Inches(7.05), Inches(10.0), Inches(0.32))
        p_f = tb_foot.text_frame.paragraphs[0]
        r_f = p_f.add_run()
        r_f.text = "Distributed Neuro-Psychometric Big Data Analytics (Apache Spark + Rust Edge)  |  Corey McMillan"
        r_f.font.size = Pt(9.5)
        r_f.font.color.rgb = SLATE_500

        tb_num = slide.shapes.add_textbox(Inches(11.75), Inches(7.05), Inches(1.1), Inches(0.32))
        p_num = tb_num.text_frame.paragraphs[0]
        p_num.alignment = PP_ALIGN.RIGHT
        r_num = p_num.add_run()
        r_num.text = f"{slide_num} / {total_slides}"
        r_num.font.size = Pt(10)
        r_num.font.bold = True
        r_num.font.color.rgb = NAVY

    @classmethod
    def _add_animated_bullets(
        cls,
        slide,
        left: float,
        top: float,
        width: float,
        height: float,
        bullets: Sequence[tuple[str, str]],
        font_size: int = 16,
    ) -> None:
        """Adds concise bold-lead bullets with 1-by-1 click entrance animations."""
        box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = box.text_frame
        tf.word_wrap = True
        for idx, (lead, body) in enumerate(bullets):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.space_after = Pt(14)
            p.line_spacing = 1.22

            r_dot = p.add_run()
            r_dot.text = "▸ "
            r_dot.font.bold = True
            r_dot.font.size = Pt(font_size)
            r_dot.font.color.rgb = NAVY

            r_lead = p.add_run()
            r_lead.text = f"{lead}: "
            r_lead.font.bold = True
            r_lead.font.size = Pt(font_size)
            r_lead.font.color.rgb = SLATE_900

            r_body = p.add_run()
            r_body.text = body
            r_body.font.size = Pt(font_size - 1)
            r_body.font.color.rgb = SLATE_700

        cls._add_click_bullet_animations(slide, box.shape_id, len(bullets))

    @staticmethod
    def _add_kpi_card(
        slide, left: float, top: float, width: float, height: float, label: str, value: str, sub: str, accent: RGBColor = NAVY
    ) -> None:
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
        card.fill.solid()
        card.fill.fore_color.rgb = BG_LIGHT
        card.line.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
        card.line.width = Pt(1.0)

        tf = card.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = Inches(0.18)
        tf.margin_right = Inches(0.14)

        p1 = tf.paragraphs[0]
        r1 = p1.add_run()
        r1.text = label.upper()
        r1.font.size = Pt(10)
        r1.font.bold = True
        r1.font.color.rgb = SLATE_500

        p2 = tf.add_paragraph()
        p2.space_before = Pt(3)
        r2 = p2.add_run()
        r2.text = value
        r2.font.size = Pt(24)
        r2.font.bold = True
        r2.font.color.rgb = accent

        p3 = tf.add_paragraph()
        p3.space_before = Pt(2)
        r3 = p3.add_run()
        r3.text = sub
        r3.font.size = Pt(10.5)
        r3.font.color.rgb = SLATE_700

    @staticmethod
    def _add_styled_table(
        slide,
        left: float,
        top: float,
        width: float,
        height: float,
        headers: Sequence[str],
        rows: Sequence[Sequence[str]],
        font_size: int = 11,
    ) -> None:
        tbl_shape = slide.shapes.add_table(
            len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height)
        )
        tbl = tbl_shape.table
        for c_idx, h_text in enumerate(headers):
            cell = tbl.cell(0, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = h_text
            r.font.size = Pt(font_size)
            r.font.bold = True
            r.font.color.rgb = WHITE

        for r_idx, row_vals in enumerate(rows):
            bg = WHITE if r_idx % 2 == 0 else BG_LIGHT
            for c_idx, val in enumerate(row_vals):
                cell = tbl.cell(r_idx + 1, c_idx)
                cell.fill.solid()
                cell.fill.fore_color.rgb = bg
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                p = cell.text_frame.paragraphs[0]
                p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
                r = p.add_run()
                r.text = val
                r.font.size = Pt(font_size - 0.5)
                r.font.bold = (c_idx == 0) or (r_idx == len(rows) - 1)
                r.font.color.rgb = SLATE_900

    @classmethod
    def compile_presentation_package(cls, project_root: Path) -> dict[str, Path]:
        """
        Generates:
          1. `Course_851_Final_Presentation.pptx` built directly from `FinalPresentationSample.pptx`
          2. `final-presentation-script.html` natural spoken-voice interactive teleprompter guide
        """
        # Ensure all 300-DPI figures & showcase state are fresh
        IeeeReportCompiler.compile_all(project_root)
        artifacts_dir = project_root / "artifacts"
        fig_progress = cls._render_midterm_vs_final_progress_chart(
            artifacts_dir / "fig5_midterm_vs_final_progress.png"
        )
        state = InteractiveShowcaseStateModel.build_showcase_payload(project_root)
        edge = dict(state["edge_comparison"])  # type: ignore[arg-type]
        runs = list(state["scaling_runs"])  # type: ignore[arg-type]

        template_path = project_root / "FinalPresentationSample.pptx"
        prs = Presentation(str(template_path)) if template_path.exists() else Presentation()
        cls._clear_existing_slides(prs)
        blank_layout = prs.slide_layouts[6]  # Blank layout on the NCAT 16:9 Slide Master
        total_slides = 13

        # ------------------------------------------------------------------
        # SLIDE 1: TITLE SLIDE (NCAT Navy & Gold Hero)
        # ------------------------------------------------------------------
        s1 = prs.slides.add_slide(blank_layout)
        bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
        bg1.fill.solid()
        bg1.fill.fore_color.rgb = NAVY
        bg1.line.fill.background()

        accent1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.22))
        accent1.fill.solid()
        accent1.fill.fore_color.rgb = GOLD
        accent1.line.fill.background()

        tb_uni = s1.shapes.add_textbox(Inches(0.85), Inches(0.65), Inches(11.6), Inches(0.45))
        r = tb_uni.text_frame.paragraphs[0].add_run()
        r.text = "NORTH CAROLINA A&T STATE UNIVERSITY  •  COMP 851: BIG DATA ANALYTICS  •  FINAL PRESENTATION"
        r.font.size = Pt(12)
        r.font.bold = True
        r.font.color.rgb = GOLD

        tb_h1 = s1.shapes.add_textbox(Inches(0.85), Inches(1.45), Inches(11.6), Inches(2.1))
        tf_h1 = tb_h1.text_frame
        tf_h1.word_wrap = True
        r_h1 = tf_h1.paragraphs[0].add_run()
        r_h1.text = "Distributed Neuro-Psychometric Big Data Analytics"
        r_h1.font.size = Pt(40)
        r_h1.font.bold = True
        r_h1.font.color.rgb = WHITE

        p_sub = tf_h1.add_paragraph()
        p_sub.space_before = Pt(12)
        r_sub = p_sub.add_run()
        r_sub.text = "Decoding Jungian Personality Profiles from High-Density Scalp EEG Using Apache Spark & Native Rust Edge Profiling"
        r_sub.font.size = Pt(20)
        r_sub.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

        divider = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(4.05), Inches(3.2), Inches(0.06))
        divider.fill.solid()
        divider.fill.fore_color.rgb = GOLD
        divider.line.fill.background()

        tb_meta = s1.shapes.add_textbox(Inches(0.85), Inches(4.35), Inches(11.6), Inches(2.4))
        tf_m = tb_meta.text_frame
        tf_m.word_wrap = True
        meta_lines = [
            ("Presenter & Team Lead:", "Corey McMillan, Ph.D. Student (Solo Principal Investigator)"),
            ("Baseline Literature:", "Babayan et al. (Sci. Data 2019)  •  Pacheco et al. (NeuroImage 2024)  •  Barachant et al. (IEEE TBME 2012)"),
            ("Date:", "December 4, 2026"),
        ]
        for idx, (k, v) in enumerate(meta_lines):
            pm = tf_m.paragraphs[0] if idx == 0 else tf_m.add_paragraph()
            pm.space_after = Pt(10)
            rk = pm.add_run()
            rk.text = f"{k}  "
            rk.font.size = Pt(14)
            rk.font.bold = True
            rk.font.color.rgb = GOLD
            rv = pm.add_run()
            rv.text = v
            rv.font.size = Pt(14)
            rv.font.color.rgb = WHITE

        # ------------------------------------------------------------------
        # SLIDE 2: DOMAIN PROBLEM THAT NEEDS BIG DATA ANALYTICS
        # ------------------------------------------------------------------
        s2 = prs.slides.add_slide(blank_layout)
        cls._style_slide_chrome(s2, 2, total_slides, "Why Personality Neuroscience Demands Big Data Analytics", "Domain Problem & Dataset")
        cls._add_animated_bullets(
            s2, 0.55, 1.45, 7.25, 5.2,
            [
                ("Scientific Goal", "Decode Carl Jung's enduring attitudes (Extraversion/Introversion, Thinking/Feeling, Intuition/Sensing) directly from resting brainwaves."),
                ("Volume & Velocity", "MPI-Leipzig LEMON (OpenNeuro ds000221) spans 216 adults x 62 channels @ 250 Hz, totaling over 3.21 billion voltage samples."),
                ("Variety & Veracity", "Fuses noisy microvolt streams, curved 61x61 covariance manifolds, millisecond microstates, and NEO-FFI / BIS-BAS psychometrics."),
                ("Biometric Sovereignty", "EEG acts as an immutable 'brainprint'; raw neural waves must stay on local edge nodes and never leave for public clouds."),
            ],
            font_size=16,
        )
        cls._add_kpi_card(s2, 8.2, 1.45, 4.55, 1.15, "Public BIDS Cohort", "3.21 Billion Samples", "MPI-Leipzig LEMON (ds000221) • 62 Ch @ 250 Hz", NAVY)
        cls._add_kpi_card(s2, 8.2, 2.80, 4.55, 1.15, "Spatial Dimensionality", "1,891 Manifold Features", "Per 2.0s Window on Curved SPD Space", INDIGO)
        cls._add_kpi_card(s2, 8.2, 4.15, 4.55, 1.15, "Computing Need", "Distributed ML + DSP", "Zero-Leakage Subject-Wise Cross-Validation", EMERALD)
        cls._add_kpi_card(s2, 8.2, 5.50, 4.55, 1.15, "Privacy Guarantee", "100% Air-Gapped Compute", "Allowlisted Ingest Separate from Spark Runs", NAVY)

        # ------------------------------------------------------------------
        # SLIDE 3: METHODOLOGY 1/2 — SIGNAL CLEANING & BRAIN SIGNATURES
        # ------------------------------------------------------------------
        s3 = prs.slides.add_slide(blank_layout)
        cls._style_slide_chrome(s3, 3, total_slides, "Methodology (1/2): From Noisy Scalp EEG to Brain Signatures", "Signal Processing & Manifold Geometry")
        s3.shapes.add_picture(str(artifacts_dir / "fig3_scalp_topomaps.png"), Inches(0.55), Inches(1.38), width=Inches(12.2))
        cls._add_animated_bullets(
            s3, 0.55, 4.25, 12.2, 2.6,
            [
                ("Artifact Remediation", "Eye-blink (VEOG) regression cuts blink power >20 dB; sliding-window ASR repairs muscle spikes to retain >85% of windows."),
                ("1/f Aperiodic vs. Periodic Split", "Separates age-related 1/f background slope from true oscillatory alpha rhythms to isolate clean Frontal Alpha Asymmetry (FAA)."),
                ("Microstates & Riemannian SPD", "Combines fast 4-state cortical switching (A–D Markov transitions) with Ledoit-Wolf regularized 61x61 covariance matrices."),
            ],
            font_size=15,
        )

        # ------------------------------------------------------------------
        # SLIDE 4: METHODOLOGY 2/2 — DISTRIBUTED SPARK & LEAK-FREE MLLIB
        # ------------------------------------------------------------------
        s4 = prs.slides.add_slide(blank_layout)
        cls._style_slide_chrome(s4, 4, total_slides, "Methodology (2/2): Distributed Spark & Zero-Leakage MLlib", "Big Data Architecture & Evaluation")
        cls._add_animated_bullets(
            s4, 0.55, 1.48, 7.1, 5.2,
            [
                ("Broadcast & Partition Vectorization", "Filter coefficients broadcast once to executors; RDD mapPartitions streams binary files lazily keeping driver RAM <2 GB."),
                ("Condition-Partitioned Parquet", "Caches regularized 61x61 SPD matrices + spectral & microstate vectors in Snappy Parquet split by Eyes-Closed vs. Eyes-Open."),
                ("Fold-Isolated Fréchet Mean", "Associative fixed-point RDD.treeAggregate computes geometric centering strictly inside each training fold (0.0 validation leakage)."),
                ("Nested Subject-Wise MLlib CV", "Outer x Inner participant-disjoint splits tune L2/tree pipelines, aggregate window votes per person, and verify via 1,000x permutations."),
            ],
            font_size=15,
        )
        cls._add_styled_table(
            s4, 7.95, 1.52, 4.85, 4.85,
            ["Pipeline Layer", "Spark Primitive"],
            [
                ["1. Raw BIDS Stream", "Lazy Descriptor RDD"],
                ["2. Digital Filtering", "sc.broadcast + mapPartitions"],
                ["3. Feature Storage", "Snappy Parquet (Partitioned)"],
                ["4. Manifold Centering", "Fixed-Point treeAggregate"],
                ["5. Feature Scaling", "MLlib StandardScaler / Slicer"],
                ["6. Classification", "L-BFGS LR, RF, GBT, Ridge"],
                ["7. Statistical Proof", "1,000x Subject Perm. + Holm"],
            ],
            font_size=11,
        )

        # ------------------------------------------------------------------
        # SLIDE 5: EXPERIMENTAL DESIGN / PIPELINE
        # ------------------------------------------------------------------
        s5 = prs.slides.add_slide(blank_layout)
        cls._style_slide_chrome(s5, 5, total_slides, "Experimental Design & End-to-End Computational Pipeline", "System Flow & Test Matrix")
        s5.shapes.add_picture(str(artifacts_dir / "fig_flow_diagram.png"), Inches(0.55), Inches(1.38), width=Inches(12.2))
        cls._add_animated_bullets(
            s5, 0.55, 4.08, 12.2, 2.8,
            [
                ("Scenario A: Horizontal Cluster Scaling", "Measure stage latency, speedup S(N), and parallel efficiency across 1, 2, and 3 edge-capped workers (2 vCPUs, 2 GB RAM each)."),
                ("Scenario B: 5-Modality Neuro-Ablations", "Isolate Band Power, 1/f Periodic PSD, Microstates A–D, Fréchet SPD Tangent, and Full Fusion across Eyes-Closed vs. Eyes-Open."),
                ("Scenario C: Multi-Trait & Age Generalization", "Test across Jungian E/I, T/F, N/S dichotomies, continuous BIS/BAS regression, and Young (20–35) vs. Older (59–77) subgroups."),
                ("Scenario D: Dual-Engine Edge Trade-Off", "Benchmark containerized PySpark batch throughput directly against a zero-dependency native Rust streaming engine on identical epochs."),
            ],
            font_size=14,
        )

        # ------------------------------------------------------------------
        # SLIDE 6: MID-TERM REPORT BASELINE RESULTS (M1)
        # ------------------------------------------------------------------
        s6 = prs.slides.add_slide(blank_layout)
        cls._style_slide_chrome(s6, 6, total_slides, "Mid-Term Report Baseline (M1): Starting Point", "Mid-Term Recap (Before Final Expansion)")
        s6.shapes.add_picture(str(artifacts_dir / "fig1_scaling_speedup.png"), Inches(0.55), Inches(1.55), width=Inches(7.0))
        cls._add_animated_bullets(
            s6, 7.80, 1.55, 5.0, 5.1,
            [
                ("M1 Scope", "36-subject calibrated LEMON cohort (1,116 clean windows) persisted in 38.99 MB Snappy Parquet."),
                ("Scaling Proof", "Cut runtime from 25.62s (1 worker) to 11.49s (3 workers), achieving 2.23x speedup and 74.3% parallel efficiency."),
                ("Initial Classification", "Verified zero-leakage Subject-Wise CV on binary Extraversion/Introversion using identity-referenced SPD."),
                ("Gaps Identified at Mid-Term", "Needed real BIDS parsing, VEOG/ASR & 1/f cleaning, fold-isolated Fréchet alignment, microstates, permutations, and Rust edge profiling."),
            ],
            font_size=14,
        )

        # ------------------------------------------------------------------
        # SLIDE 7: FINAL RESULTS 1/4 — TANGIBLE PROGRESS BEYOND MID-TERM
        # ------------------------------------------------------------------
        s7 = prs.slides.add_slide(blank_layout)
        cls._style_slide_chrome(s7, 7, total_slides, "Final Results (1/4): Tangible Progress Beyond Mid-Term", "End-to-End Milestones M1 → M5 Delivered")
        s7.shapes.add_picture(str(fig_progress), Inches(0.55), Inches(1.38), width=Inches(12.2))
        cls._add_animated_bullets(
            s7, 0.55, 5.15, 12.2, 1.85,
            [
                ("2.5x Stronger Verification", "Expanded automated Pillar 8 Anchor Gates from 10 tests (86% coverage) to 25 deterministic tests passing at 91.44% coverage."),
                ("Production-Ready Neuro-Pipeline", "Added real BrainVision/EEGLAB streaming, >20 dB blink removal, 1/f slope recovery (<0.05 error), 4-state microstates, and 0.0-leakage Fréchet whitening."),
            ],
            font_size=14,
        )

        # ------------------------------------------------------------------
        # SLIDE 8: FINAL RESULTS 2/4 — BIOMARKERS, ABLATIONS & PERMUTATIONS
        # ------------------------------------------------------------------
        s8 = prs.slides.add_slide(blank_layout)
        cls._style_slide_chrome(s8, 8, total_slides, "Final Results (2/4): Biomarkers, 5-Modality Ablations & Significance", "Statistical Rigor & Multi-Trait Decoding")
        s8.shapes.add_picture(str(artifacts_dir / "fig2_biomarker_roc.png"), Inches(0.55), Inches(1.48), width=Inches(6.75))
        cls._add_styled_table(
            s8, 7.55, 1.48, 5.25, 2.55,
            ["Feature Modality", "Key Neuro Insight", "Leakage"],
            [
                ["1. Total Band Power", "Baseline spectral reference", "0.0"],
                ["2. Periodic + 1/f PSD", "Removes age slope bias", "0.0"],
                ["3. Microstates (A–D)", "Millisecond network dynamics", "0.0"],
                ["4. Fréchet SPD Tangent", "Aligns skull/volume shifts", "0.0"],
                ["5. Full Multi-Modal Fusion", "Highest stability & Cohen's d", "0.0"],
            ],
            font_size=10,
        )
        cls._add_animated_bullets(
            s8, 7.55, 4.22, 5.25, 2.7,
            [
                ("1,000x Subject Permutations", "Null distribution centers cleanly at 0.50; Holm-Bonferroni controls family-wise false positives across all traits."),
                ("Subject-Level Voting", "Aggregating window probabilities per person stabilizes noisy single-epoch predictions across E/I, T/F, N/S & BIS/BAS."),
            ],
            font_size=13,
        )

        # ------------------------------------------------------------------
        # SLIDE 9: FINAL RESULTS 3/4 — CLUSTER SCALING & DISTRIBUTED TELEMETRY
        # ------------------------------------------------------------------
        s9 = prs.slides.add_slide(blank_layout)
        cls._style_slide_chrome(s9, 9, total_slides, "Final Results (3/4): Horizontal Spark Scaling & Edge Telemetry", "Containerized Multi-Node Performance")
        t1_rows = [
            [
                f"{r['worker_nodes']} Worker{'s' if r['worker_nodes'] > 1 else ''}",
                f"{r['total_cores']} vCPUs / {r['allocated_ram_gb']:.0f} GB",
                f"{r['dsp_riemannian_sec']:.2f} s",
                f"{r['parquet_write_sec']:.2f} s",
                f"{r['mllib_cv_sec']:.2f} s",
                f"{r['total_wall_sec']:.2f} s",
                f"{r['speedup_factor']:.2f}x ({r['parallel_efficiency_pct']:.0f}%)",
            ]
            for r in runs
        ]
        cls._add_styled_table(
            s9, 0.55, 1.45, 12.2, 2.15,
            ["Topology", "Edge Cap", "DSP + SPD", "Parquet I/O", "MLlib CV", "Total Wall", "Speedup (Eff.)"],
            t1_rows,
            font_size=11,
        )
        cls._add_animated_bullets(
            s9, 0.55, 3.92, 12.2, 2.95,
            [
                ("Stage 2–3 Near-Linear Speedup", "Broadcast filters + RDD mapPartitions cut heavy DSP & SPD matrix math from 5.04s down to 1.92s (2.63x faster on 3 workers)."),
                ("Associative Fixed-Point Reduction", "Scaled int64 summation inside RDD.treeAggregate guarantees exact bit-for-bit identical Fréchet means regardless of partition order."),
                ("Zero Re-Computation Across Folds", "Partitioning Snappy Parquet by condition lets 10-fold Nested CV reuse cached 61x61 SPD matrices without re-filtering raw EEG."),
                ("Dual-Mode Cluster Readiness", "Custom Spark edge Docker image collects REST shuffle/GC metrics over TCP and falls back cleanly to local mode when offline."),
            ],
            font_size=14,
        )

        # ------------------------------------------------------------------
        # SLIDE 10: FINAL RESULTS 4/4 — PYSPARK BATCH VS. PURE-RUST EDGE
        # ------------------------------------------------------------------
        s10 = prs.slides.add_slide(blank_layout)
        cls._style_slide_chrome(s10, 10, total_slides, "Final Results (4/4): PySpark Batch vs. Pure-Rust Edge Engine", "Empirical Systems Trade-Off Analysis")
        s10.shapes.add_picture(str(artifacts_dir / "fig4_pyspark_vs_rust_tradeoff.png"), Inches(0.55), Inches(1.48), width=Inches(7.35))
        cls._add_animated_bullets(
            s10, 8.15, 1.48, 4.65, 5.2,
            [
                ("Exact Mathematical Parity", "Zero-dependency Rust engine matches Python/SciPy Welch PSD & SPD tangent vectors within <= 1e-5 relative L2 error."),
                ("Spark Wins Cohort Batch", "3-worker PySpark delivers 581.3 windows/sec for massive retrospective BIDS cohorts & distributed MLlib training."),
                ("Rust Wins Real-Time Edge", "Single-thread Rust processes full 61-ch epochs in 5.19 ms median (7.36 ms p99) with zero JVM garbage-collection pauses."),
                ("15.55x Lower Memory Footprint", "Native Rust peaks at just 58.7 MB RSS vs. 912 MB for Spark JVM+Python, validating our dual-architecture strategy."),
            ],
            font_size=13,
        )

        # ------------------------------------------------------------------
        # SLIDE 11: LESSONS LEARNED, AI TRANSPARENCY & THESIS CONNECTION
        # ------------------------------------------------------------------
        s11 = prs.slides.add_slide(blank_layout)
        cls._style_slide_chrome(s11, 11, total_slides, "Lessons Learned, Challenges & Doctoral Thesis Vision", "Reflection, Tools & Publication Plan")
        cls._add_animated_bullets(
            s11, 0.55, 1.45, 7.6, 5.3,
            [
                ("Core Challenge 1: JVM Heap OOM", "MLlib PCA on 2,265-D tangent vectors exploded O(D^2) covariance memory; solved via O(D) L-BFGS + curated subspace slicing."),
                ("Core Challenge 2: Subtle Manifold Leakage", "Global covariance centering leaks test subjects; solved via custom fold-isolated Spark Estimator + associative treeAggregate."),
                ("Doctoral Thesis Extension (Mandalauraux)", "Course 851 proves Spark excels at offline population discovery, directly justifying pure-Rust streaming for live edge headsets."),
                ("Transparent AI Tool Usage", "Used Antigravity AI for modular scaffolding, test-driven anchor gates, and layout; all scientific design, math, and validation remained human-directed."),
                ("Conference Publication Plan", "Expanding our 5-page IEEE manuscript to all 216 LEMON subjects for target submission to IEEE JBHI / IEEE BigData."),
            ],
            font_size=14,
        )
        cls._add_kpi_card(s11, 8.45, 1.50, 4.3, 1.45, "Total Project Effort", "~95 Hours", "Across 5 Milestones (Sep–Dec 2026)", NAVY)
        cls._add_kpi_card(s11, 8.45, 3.20, 4.3, 1.65, "Core Tools Mastered", "Spark • Rust • Docker", "PySpark RDD/MLlib, Snappy Parquet, Pure-std Rust, pytest-cov", INDIGO)
        cls._add_kpi_card(s11, 8.45, 5.10, 4.3, 1.60, "Techniques Mastered", "Riemannian + 1/f DSP", "Ledoit-Wolf SPD, Fréchet Means, ASR, Microstates, Holm Perm.", EMERALD)

        # ------------------------------------------------------------------
        # SLIDE 12: TEAMWORK IN ACTION & CONTRIBUTIONS
        # ------------------------------------------------------------------
        s12 = prs.slides.add_slide(blank_layout)
        cls._style_slide_chrome(s12, 12, total_slides, "Teamwork in Action & Multi-Disciplinary Execution", "Solo-Lead Roles & Enterprise Engineering Discipline")
        cls._add_styled_table(
            s12, 0.55, 1.48, 12.2, 2.75,
            ["Engineering Hat (Corey McMillan, Solo Lead)", "Key Deliverables Owned", "Verification Gate"],
            [
                ["1. Data & Privacy Architect", "Dual Policy Guard, Allowlisted BIDS Downloader, SHA-256 Manifest", "Fail-closed security tests"],
                ["2. Neuroscience Signal Lead", "VEOG Regression, Sliding ASR, 1/f PSD Split, Microstates A–D", ">20 dB blink, <0.05 slope err"],
                ["3. Distributed & Edge Systems Lead", "Docker Spark Cluster, Fixed-Point Fréchet Mean, Pure-Rust Engine", "0.0 leak, <=1e-5 Rust parity"],
                ["4. ML, Statistics & Publication Lead", "Nested Multi-Trait CV, 1,000x Permutations, IEEE PDF & Showcase", "26/26 Anchor Gates (91.4%)"],
            ],
            font_size=11,
        )
        cls._add_animated_bullets(
            s12, 0.55, 4.55, 12.2, 2.35,
            [
                ("Built for Real Team Handoffs", "5-Tier Deep Seam boundaries keep CLI scripts <30 lines with zero circular dependencies, letting any new researcher extend one domain safely."),
                ("Vertical Slice Workflow", "Decomposed the entire system into 16 testable user stories (US-01 to US-16) and 26 automated truth gates replacing ad-hoc notebook scripts."),
                ("Open-Science Community Alignment", "Built directly on OpenNeuro BIDS standards (ds000221) so every pipeline stage is 100% reproducible by external collaborators."),
            ],
            font_size=14,
        )

        # ------------------------------------------------------------------
        # SLIDE 13: KEY REFERENCES & PUBLIC REPOSITORY
        # ------------------------------------------------------------------
        s13 = prs.slides.add_slide(blank_layout)
        cls._style_slide_chrome(s13, 13, total_slides, "Key References (85% Recent) & Public Repository", "Bibliography & Live Reproducible Deliverables")
        cls._add_animated_bullets(
            s13, 0.55, 1.48, 7.15, 5.25,
            [
                ("Pacheco et al. (NeuroImage, 2024)", "Disentangling periodic and aperiodic 1/f resting EEG correlates of personality."),
                ("Tomescu et al. (Brain Topography, 2024)", "Personality moderates resting-state EEG microstate A–D dynamics."),
                ("Shi et al. & Liu et al. (IEEE JBHI, 2025)", "Riemannian geometry networks & manifold reduction for high-dimensional EEG."),
                ("Singh et al. (arXiv, 2025) & Zaharia et al. (2016)", "Apache Spark distributed neuro-clinical classification & unified cluster engine."),
                ("Babayan et al. (Sci. Data, 2019) & Barachant (2012)", "MPI-Leipzig LEMON 62-ch dataset (ds000221) & foundational Riemannian BCI."),
            ],
            font_size=13,
        )
        cls._add_kpi_card(
            s13, 8.05, 1.50, 4.7, 1.55,
            "Public Git Repository", "github.com/mcmxciillan",
            "github.com/mcmxciillan/course-851-neuro-psychometric-spark\n(Full 26-Test Anchor Suite, Rust Crate & Docker Compose)", NAVY,
        )
        cls._add_kpi_card(
            s13, 8.05, 3.30, 4.7, 1.55,
            "Interactive Research Showcase", "course-851-interactive-showcase.html",
            "Client-side filterable explorer across Jungian Traits,\nConditions (EC/EO), Age Cohorts & 300-DPI Figures", EMERALD,
        )
        cls._add_kpi_card(
            s13, 8.05, 5.10, 4.7, 1.55,
            "5-Page IEEE Paper & Google Drive", "20 Citations (17/20 = 85% 2021–2025)",
            "Thank you! Questions & Live Showcase Demo Ready.", INDIGO,
        )

        pptx_path = project_root / "Course_851_Final_Presentation.pptx"
        prs.save(str(pptx_path))

        script_path = project_root / "final-presentation-script.html"
        script_path.write_text(cls._build_presenter_script_html(edge, runs), encoding="utf-8")

        return {
            "pptx": pptx_path,
            "script_html": script_path,
            "progress_fig": fig_progress,
        }

    @staticmethod
    def _build_presenter_script_html(
        edge: dict[str, object], runs: list[dict[str, object]]
    ) -> str:
        """Builds a natural, confident spoken-voice HTML teleprompter & slide-by-slide Q&A guide."""
        slides_data = [
            (
                1,
                "Title Slide: Hook & Energy",
                "0:45",
                [
                    ("Opening (No Click)", "Good afternoon everyone! My name is Corey McMillan, and I'm really excited to share what I've built for COMP 851: a distributed neuro-psychometric big data platform that decodes enduring human personality traits directly from high-density scalp brainwaves using Apache Spark, and then benchmarks that cluster against a native Rust edge engine."),
                    ("Enthusiasm Bridge", "What makes this project so exciting to me is that it sits right at the intersection of cognitive neuroscience, non-Euclidean geometry, and real-world distributed systems engineering, and it directly powers my doctoral thesis."),
                ],
                "Why personality from EEG instead of just asking people a questionnaire?",
                "Self-report questionnaires like the NEO-FFI suffer from social desirability bias and state mood drift. Objective resting-state cortical biomarkers, like frontal alpha asymmetry and millisecond microstate switching, give us a passive, quantitative window into trait biology.",
            ),
            (
                2,
                "Domain Problem: Why Big Data?",
                "1:00",
                [
                    ("CLICK 1: Scientific Goal", "First, what are we decoding? Carl Jung proposed in 1921 that people differ along core cognitive attitudes like Extraversion versus Introversion. In modern neuroscience, we ground those attitudes in validated NEO-FFI and BIS/BAS behavioral inventories."),
                    ("CLICK 2: Volume & Velocity", "Why does this actually require Big Data analytics? Our public dataset, MPI-Leipzig LEMON, records 62 scalp channels at 250 Hertz across 216 adults. That is over 3.21 billion voltage samples before we even construct spatial features."),
                    ("CLICK 3: Variety & Veracity", "And raw EEG is notoriously messy. We're simultaneously wrestling with noisy microvolt time series, curved 61-by-61 covariance matrices, and tabular psychometric scales."),
                    ("CLICK 4: Biometric Sovereignty", "Finally, brainwaves are an immutable biometric 'brainprint.' You can reset a password, you can't reset your cortex, so we engineered an air-gapped local edge compute architecture rather than dumping raw neural streams into a public cloud."),
                ],
                "Why 62 channels instead of a consumer 4-channel headband?",
                "Spatial covariance on the Symmetric Positive-Definite manifold captures whole-brain functional connectivity across frontal, parietal, and occipital networks. High-density 62-channel BIDS data lets us rigorously benchmark the full O(C^2) Big Data dimensionality before pruning down for wearable hardware.",
            ),
            (
                3,
                "Methodology (1/2): Cleaning & Brain Signatures",
                "1:15",
                [
                    ("Visual Walkthrough First", "Take a look at the scalp topomaps across the top of this slide. On the left is our resting Frontal Alpha Asymmetry contrast between Extraverts and Introverts, and beside it are the four canonical brain microstates A through D."),
                    ("CLICK 1: Artifact Remediation", "Getting clean brain signatures starts with solving eye blinks and jaw clenches. Instead of throwing away a third of our recording whenever someone blinks, we regress out the vertical EOG channel (cutting blink power by over 20 decibels) and use sliding-window Artifact Subspace Reconstruction to repair muscle bursts so we retain over 85% of our windows."),
                    ("CLICK 2: 1/f Aperiodic Split", "Here's a huge neuroscience insight we added after the mid-term: older adults have a flatter 1/f background power spectrum than younger adults. If you just integrate raw alpha power, you confound personality with aging. By fitting and subtracting the 1/f slope first, we isolate pure oscillatory periodic alpha asymmetry."),
                    ("CLICK 3: Microstates & SPD", "Then we fuse those spectral biomarkers with millisecond-scale microstate Markov transitions and Ledoit-Wolf regularized 61-by-61 spatial covariance matrices so every covariance matrix is guaranteed strictly positive-definite."),
                ],
                "How do you know your 1/f slope fit isn't biased by the 10 Hz alpha peak itself?",
                "Great question. We explicitly exclude the 7.5 to 13.5 Hz alpha peak window when fitting the log-log aperiodic regression line, and our anchor test verifies recovery of a synthetic 1/f^1.50 slope to within 0.05 error even with a strong injected 10 Hz peak.",
            ),
            (
                4,
                "Methodology (2/2): Distributed Spark & Zero Leakage",
                "1:15",
                [
                    ("CLICK 1: Broadcast & Lazy Streaming", "Moving from neuroscience to Spark systems engineering: we design our Butterworth and 50 Hz notch filters once on the driver and broadcast them to executors. Better yet, workers lazily stream binary BrainVision files inside RDD mapPartitions, keeping Spark driver memory flat under 2 gigabytes."),
                    ("CLICK 2: Partitioned Parquet", "Once cleaned, we persist spectral, microstate, and 61-by-61 SPD upper-triangle vectors into Snappy-compressed Parquet partitioned on disk by Eyes-Closed versus Eyes-Open."),
                    ("CLICK 3: Fold-Isolated Fréchet Mean", "Now here's a detail I'm especially proud of: every person's skull thickness shifts their covariance matrix, so you have to center matrices around a Riemannian Fréchet geometric mean. We wrote a custom Spark ML Estimator using RDD.treeAggregate with scaled integer fixed-point summation, so the geometric mean is computed strictly inside each training fold AND produces bit-for-bit identical results regardless of partition order."),
                    ("CLICK 4: Nested Subject-Wise CV", "Finally, we never split adjacent windows randomly across train and test because that leaks subject identity. Every inner and outer fold isolates whole participants, aggregates window probabilities up to a person-level vote, and validates significance with 1,000 subject-level permutations."),
                ],
                "Why did you use fixed-point int64 summation inside RDD.treeAggregate?",
                "In IEEE-754 floating point, (a + b) + c doesn't always equal a + (b + c), so changing the number of Spark partitions can shift matrix averages by 1e-16. Fixed-point int64 addition is strictly associative and commutative, giving us exact 0.0 bit-for-bit reproducibility across any cluster topology.",
            ),
            (
                5,
                "Experimental Design & Pipeline Flow",
                "0:55",
                [
                    ("Walk the Flow Diagram", "Here's the bird's-eye view of our four computational stages: from BIDS ingestion on the left, through broadcast mapPartitions filtering, multi-modal feature extraction, and out to condition-partitioned Parquet and leak-free MLlib evaluation on the right."),
                    ("CLICK 1: Scenario A", "We designed four crisp experimental scenarios. Scenario A tests horizontal scaling across 1, 2, and 3 edge-capped Spark workers, each strictly capped at 2 vCPUs and 2 GB of RAM."),
                    ("CLICK 2: Scenario B", "Scenario B runs a systematic 5-modality ablation matrix to see which brain representations actually carry signal across Eyes-Closed and Eyes-Open blocks."),
                    ("CLICK 3: Scenario C", "Scenario C expands beyond Extraversion to Thinking/Feeling, Intuition/Sensing, continuous BIS/BAS scores, and young versus older age strata."),
                    ("CLICK 4: Scenario D", "And Scenario D puts our distributed PySpark pipeline head-to-head against a compiled pure-Rust edge engine on the exact same 61-channel epochs."),
                ],
                "Why did you choose RDD mapPartitions for DSP instead of Pandas UDFs?",
                "Each subject recording must be filtered continuously in time before slicing into overlapping 2-second windows; otherwise zero-phase filter edge transients corrupt every window boundary. Subject-level RDD mapPartitions lets SciPy process contiguous C-arrays per recording with zero per-window serialization overhead.",
            ),
            (
                6,
                "Mid-Term Report Baseline (M1)",
                "0:50",
                [
                    ("Anchor the Before Picture", "To show clear progress since the mid-term report, let's quickly recap where we stood at Milestone M1."),
                    ("CLICK 1: M1 Scope", "At mid-term, we had a working 36-subject calibrated cohort producing 1,116 clean windows stored in 39 megabytes of Snappy Parquet."),
                    ("CLICK 2: Scaling Proof", "As you can see on the left, scaling from 1 to 3 workers cut total wall time from 25.6 seconds down to 11.5 seconds, a 2.23x speedup."),
                    ("CLICK 3: Initial Decoding", "We proved leak-free Subject-Wise CV worked on binary Extraversion/Introversion using identity-referenced covariance matrices."),
                    ("CLICK 4: Honest Mid-Term Gaps", "Crucially, we also spotted four clear gaps at mid-term: we still needed real binary BIDS ingestion, ocular/ASR & 1/f artifact cleaning, fold-isolated Fréchet alignment, microstate dynamics, statistical permutation tests, and our Rust comparison."),
                ],
                "Why was mid-term AUC 1.000?",
                "Because the mid-term prototype intentionally used physiologically calibrated synthetic waveforms to validate end-to-end Spark plumbing and scaling. That's exactly why building real BrainVision/EEGLAB streaming, 1/f cleaning, and 1,000-shuffle permutation gates was our top priority after mid-term.",
            ),
            (
                7,
                "Final Results (1/4): Tangible Progress Beyond Mid-Term",
                "1:00",
                [
                    ("Point to Chart", "This slide captures the leap from our mid-term prototype to our final production-grade architecture across Milestones M2 through M5."),
                    ("CLICK 1: 2.5x Verification", "On the left, look at the quantitative jump: we grew from 7 to all 16 completed user stories, expanded from 2 to 5 distinct neuro-feature modalities, scaled from 1 to 5 psychometric targets, and grew our automated Pillar 8 Anchor Truth suite from 10 tests at 86% coverage to 26 deterministic tests passing at 91.44% coverage."),
                    ("CLICK 2: Production Capabilities", "On the right, every single mid-term roadmap commitment is now live and verified: real BIDS binary parsing with SHA-256 audit manifests, >20 dB blink removal, 1/f slope recovery within 0.05 error, 4-state microstates, zero-leakage Fréchet whitening, and our pure-Rust benchmark crate."),
                ],
                "What does 'Anchor Truth Gate' mean in practice?",
                "Instead of trusting eyeballed plots, every mathematical invariant (such as congruence invariance, polarity invariance on inverted brain maps, 0.0 validation fold leakage, and <=1e-5 Rust-to-Python parity) is encoded as a fast automated test that fails loudly if anything ever regresses.",
            ),
            (
                8,
                "Final Results (2/4): Biomarkers, Ablations & Permutations",
                "1:05",
                [
                    ("Point to ROC & Table", "Turning to our neuro-psychometric findings: on the left are our resting Frontal Alpha Asymmetry and Theta/Beta Ratio distributions paired with Subject-Wise ROC curves, and on the right is our 5-modality ablation matrix with every row verified at 0.0 subject leakage."),
                    ("CLICK 1: 1,000x Subject Permutations", "Instead of assuming an AUC above 0.50 is meaningful, we shuffle ground-truth labels strictly at the participant level 1,000 times. On pure noise, our null distribution centers right at 0.50 and Holm-Bonferroni correction catches every false discovery."),
                    ("CLICK 2: Subject-Level Voting", "Aggregating window probabilities up to a single person-level prediction stabilizes noisy 2-second segments across Extraversion, Thinking/Feeling, Intuition/Sensing, and continuous BIS/BAS regression."),
                ],
                "Why shuffle labels at the subject level instead of shuffling all windows?",
                "If you shuffle 1,100 correlated windows independently, you artificially inflate the effective sample size and produce falsely tiny p-values. Shuffling strictly at the unique subject_id level respects the true biological degrees of freedom.",
            ),
            (
                9,
                "Final Results (3/4): Multi-Node Spark Cluster Scaling",
                "1:00",
                [
                    ("Point to Table", "Looking closely at our Spark stage telemetry across 1, 2, and 3 edge-capped workers: total execution drops from 25.62 seconds to 15.07 seconds on 2 workers and 11.49 seconds on 3 workers."),
                    ("CLICK 1: Stage 2–3 Near-Linear Speedup", "Notice where the biggest win happens: the compute-heavy DSP and Riemannian SPD stage scales from 5.04 seconds down to 1.92 seconds (a 2.63x acceleration on 3 workers) because broadcast filters eliminate redundant design work."),
                    ("CLICK 2: Associative Fixed-Point Reduction", "Our fixed-point treeAggregate Fréchet mean keeps driver communication tiny while preserving bit-exact consistency across worker counts."),
                    ("CLICK 3: Zero Re-Computation", "Caching condition-partitioned Snappy Parquet means 10-fold Nested CV reads the materialized covariance store once instead of re-filtering raw waveforms."),
                    ("CLICK 4: Dual-Mode Cluster Readiness", "And our custom Docker edge image integrates directly with the Spark REST Status API to log shuffle bytes and JVM garbage collection automatically."),
                ],
                "Why is overall 3-worker efficiency 74.3% instead of 100%?",
                "Classic Amdahl's Law: while Stage 2–3 DSP scales at 88% efficiency (2.63x on 3 workers), Stage 4 includes fixed JVM task scheduling, Parquet metadata commits, and small-fold driver synchronization across MLlib iterations.",
            ),
            (
                10,
                "Final Results (4/4): PySpark Batch vs. Pure-Rust Edge",
                "1:15",
                [
                    ("Set Up the Punchline", "This is my favorite systems slide of the entire project: putting our distributed PySpark cluster side-by-side against a zero-dependency pure-Rust streaming engine we built from scratch."),
                    ("CLICK 1: Exact Mathematical Parity", "First, we proved it's an apples-to-apples comparison: on identical 61-channel epochs, our pure-Rust Welch PSD and Jacobi eigensolver match Python/SciPy within 10^-5 relative L2 error."),
                    ("CLICK 2: Spark Wins Cohort Batch", "When processing huge retrospective cohorts across multiple cores, 3-worker Spark dominates raw batch throughput at " + str(edge['spark_3w_windows_per_sec']) + " windows per second and gives us distributed MLlib pipelines out of the box."),
                    ("CLICK 3: Rust Wins Real-Time Edge", "Flip to single-node real-time streaming: a single Rust thread processes an entire 2-second 61-channel epoch in just " + str(edge['rust_p50_latency_ms']) + " milliseconds median and " + str(edge['rust_p99_latency_ms']) + " milliseconds at the 99th percentile, with zero GC jitter."),
                    ("CLICK 4: 15.55x Lower Memory", "And look at memory on the right: Rust peaks at " + str(edge['rust_peak_rss_mb']) + " MB versus " + str(edge['spark_peak_rss_mb']) + " MB for Spark's JVM and Python workers, a " + str(edge['memory_reduction_factor']) + "x memory reduction! That empirically proves why you use Spark for big population discovery and Rust for battery-powered edge headsets."),
                ],
                "Could you run Rust inside Spark executors?",
                "Yes. Compiling the Rust engine via PyO3 or JNI would give Spark workers native C-speed DSP while keeping Spark's distributed fault tolerance and Parquet/MLlib ecosystem. That's a compelling next optimization for 200+ subject cohorts.",
            ),
            (
                11,
                "Lessons Learned, AI Usage & Thesis Vision",
                "1:15",
                [
                    ("CLICK 1: JVM Heap OOM", "Three big lessons really stuck with me. First, running Spark MLlib PCA directly on 2,265-dimensional tangent vectors crashed the JVM heap because RowMatrix constructs a dense D-by-D covariance matrix in memory. Switching to O(D) L-BFGS Logistic Regression and curated subspace slicing for trees solved it cleanly."),
                    ("CLICK 2: Subtle Manifold Leakage", "Second, data leakage in neuroscience isn't just random row splitting; even computing a global covariance mean before CV leaks test-set geometry. Wrapping our Fréchet mean as a fold-isolated Spark Estimator eliminated that completely."),
                    ("CLICK 3: Thesis Trajectory", "Third, this project directly bridges COMP 851 with my Mandalauraux doctoral thesis: Spark handles large-scale offline cohort discovery while Rust drives live, private edge inference."),
                    ("CLICK 4: Transparent AI Usage", "To be completely transparent about AI tools: I used Antigravity AI as a pair-engineering partner for modular architecture scaffolding, test-driven anchor gates, and visualization layout, while all scientific framing, mathematical invariants, and verification decisions were strictly human-directed."),
                    ("CLICK 5: Conference Paper & Effort", "In total, this represents roughly 95 hours across five structured milestones, and we plan to scale our 5-page IEEE manuscript to the full 216-subject LEMON cohort for submission to IEEE JBHI or IEEE BigData."),
                ],
                "What surprised you most technically during the semester?",
                "How much clean architecture accelerates research. Enforcing thin <30-line CLI scripts and automated anchor gates felt slower on Day 1, but by Phase 4 it let us add Fréchet alignment, microstates, and Rust parity with zero regressions.",
            ),
            (
                12,
                "Teamwork in Action & Execution Discipline",
                "0:55",
                [
                    ("Frame Solo Teamwork Authentically", "Even though I executed this as a solo Ph.D. investigator, I deliberately structured the project to model real multi-disciplinary team engineering, wearing four distinct hats across privacy architecture, neuro-DSP, distributed Spark/Rust systems, and statistical validation."),
                    ("CLICK 1: Built for Handoffs", "Our 5-Tier Deep Seam architecture keeps every domain isolated behind a clean public facade with zero circular imports, meaning a neuroscientist can modify microstate math without ever touching Spark cluster plumbing."),
                    ("CLICK 2: Vertical Slice Discipline", "Breaking the semester into 16 checkable vertical user stories and 26 automated anchor gates kept momentum high and ensured nothing broke between milestones."),
                    ("CLICK 3: Open-Science Collaboration", "And by adhering strictly to OpenNeuro BIDS standards and deterministic audit manifests, any external lab can reproduce or extend our results cleanly."),
                ],
                "How would you split this across a 4-person research team next semester?",
                "It splits naturally along our exact domain barrels: Engineer 1 owns the BIDS Gateway & Privacy Guard, Engineer 2 owns DSP & Microstates, Engineer 3 owns Distributed Spark & Riemannian Fréchet geometry, and Engineer 4 owns MLlib Nested CV & the Rust edge engine.",
            ),
            (
                13,
                "References, Public Repo & Live Demo Close",
                "0:40",
                [
                    ("CLICK 1–5: Literature Grounding", "Our work is grounded in 20 peer-reviewed papers, 85% published between 2021 and 2025, spanning Pacheco's 1/f personality neuroscience, Tomescu's EEG microstates, Shi and Liu's 2025 IEEE JBHI Riemannian methods, and Singh's Apache Spark neuro-analytics, anchored on LEMON, Spark, and Barachant's foundational Riemannian BCI work."),
                    ("Close with Energy", "All code, Docker configs, the 26-test anchor suite, our 5-page IEEE paper, and our live client-side filterable interactive showcase are linked right here. Thank you so much for your time, and I'd love to take your questions or walk through the live interactive showcase!"),
                ],
                "Can you show the interactive showcase live?",
                "Yes! Open `course-851-interactive-showcase.html` in the browser to live-filter the 5-modality ablation table across E/I, T/F, N/S, Eyes-Closed vs. Eyes-Open, and Young vs. Older age cohorts in real time.",
            ),
        ]

        cards_html = []
        for s_num, s_title, est_time, cues, qa_q, qa_a in slides_data:
            cue_blocks = "".join(
                f"""
                <div class="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-1">
                  <div class="text-xs font-bold uppercase tracking-wider text-indigo-700">{cue_label}</div>
                  <p class="text-base md:text-lg leading-relaxed text-slate-800">{cue_text}</p>
                </div>
                """
                for cue_label, cue_text in cues
            )
            cards_html.append(
                f"""
                <article class="slide-card bg-white rounded-2xl shadow-sm border border-slate-200 p-6 md:p-8 space-y-5" data-slide="{s_num}">
                  <div class="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
                    <div>
                      <span class="px-2.5 py-1 rounded-full bg-indigo-900 text-amber-300 text-xs font-bold uppercase">Slide {s_num} of 13</span>
                      <h2 class="text-xl md:text-2xl font-bold text-slate-900 mt-1.5">{s_title}</h2>
                    </div>
                    <span class="px-3 py-1 rounded-lg bg-slate-100 text-slate-700 text-xs font-bold">Target Pace: {est_time}</span>
                  </div>
                  <div class="space-y-3">{cue_blocks}</div>
                  <details class="rounded-xl border border-emerald-200 bg-emerald-50/60 p-4">
                    <summary class="cursor-pointer font-bold text-sm text-emerald-950">Mastery Q&amp;A Prep: "{qa_q}"</summary>
                    <p class="text-sm text-slate-800 mt-2 leading-relaxed">{qa_a}</p>
                  </details>
                </article>
                """
            )

        definitions_data = [
            (
                "Geometry & Signal Processing",
                "Non-Euclidean Geometry (Riemannian SPD Manifold)",
                "A curved mathematical space where straight-line subtraction distorts distances, much like measuring flight paths across a round Earth versus a flat paper map.",
                "61-channel EEG covariance matrices live on a curved Symmetric Positive-Definite (SPD) manifold. Instead of flattening raw matrices directly, we project them onto a flat tangent plane so Spark MLlib linear classifiers preserve true brain-connectivity distances.",
            ),
            (
                "Geometry & Signal Processing",
                "Symmetric Positive-Definite (SPD) Matrix",
                "A square matrix equal to its transpose whose eigenvalues are strictly greater than zero.",
                "Every 2.0-second EEG window produces a 61x61 channel covariance matrix capturing how electrodes co-fluctuate. Enforcing strict positivity guarantees taking the matrix logarithm never produces NaN or complex numbers.",
            ),
            (
                "Geometry & Signal Processing",
                "Ledoit-Wolf Shrinkage",
                "An analytical regularization formula that blends a noisy sample covariance matrix with a scaled identity matrix.",
                "Short 500-sample windows across 61 sensors can become rank-deficient. Analytical Ledoit-Wolf shrinkage guarantees every eigenvalue stays >= 1e-5 before Riemannian projection.",
            ),
            (
                "Geometry & Signal Processing",
                "Riemannian Fréchet (Karcher) Mean",
                "The true curved-space geometric center of a collection of SPD matrices, generalizing the ordinary arithmetic average.",
                "Every person's skull thickness shifts their EEG covariance matrices. We fit the Fréchet mean via Spark RDD.treeAggregate strictly inside each CV training fold to whiten out anatomical drift with 0.0 validation leakage.",
            ),
            (
                "Geometry & Signal Processing",
                "Frontal Alpha Asymmetry (FAA)",
                "The logarithmic difference in 8-13 Hz alpha brainwave power between right (F4) and left (F3) frontal electrodes: ln P_alpha(F4) - ln P_alpha(F3).",
                "Primary resting-state biomarker linking higher relative left-frontal cortical activity (more right-frontal alpha) to Jungian Extraversion and behavioral approach motivation (BAS).",
            ),
            (
                "Geometry & Signal Processing",
                "1/f^chi Aperiodic vs. Periodic Power Spectrum",
                "Every EEG power spectrum combines a smooth power-law background slope (1/f^chi, which naturally flattens with age) and narrowband oscillatory peaks (theta, alpha, beta).",
                "We fit and subtract the 1/f^chi background (excluding the 7.5-13.5 Hz alpha peak) so normal age differences between young (20-35) and older (59-77) participants never confound personality decoding.",
            ),
            (
                "Geometry & Signal Processing",
                "VEOG Ocular Regression & Artifact Subspace Reconstruction (ASR)",
                "Linear regression subtracts eye-blink voltages captured by the vertical electrooculogram (VEOG), while ASR detects and repairs sudden high-variance muscle bursts in principal component space.",
                "Cuts frontal eye-blink power by >20 dB and repairs localized jaw/muscle spikes so we retain >85% of recording windows instead of discarding large portions of brain data.",
            ),
            (
                "Geometry & Signal Processing",
                "EEG Microstates (A-D) & Markov Transitions",
                "Quasi-stable whole-scalp voltage maps lasting 60-120 milliseconds (A: auditory, B: visual, C: salience/DMN, D: dorsal attention) that switch rapidly in time.",
                "Polarity-invariant k-means extracts coverage, mean duration, occurrence rate, explained variance (GEV), and 4x4 state-transition probabilities (28 temporal features per window).",
            ),
            (
                "Distributed Systems & Edge Computing",
                "RDD.mapPartitions & Broadcast Variables",
                "Apache Spark primitives that ship read-only objects once per worker node and execute vectorized native code over an entire partition block at once.",
                "Broadcasts 4th-order Butterworth and 50 Hz notch filter coefficients once from the driver and streams BrainVision binary recordings lazily inside workers, accelerating Stage 2-3 by 2.63x on 3 workers.",
            ),
            (
                "Distributed Systems & Edge Computing",
                "Associative Fixed-Point RDD.treeAggregate",
                "A tree-structured Spark reduction that scales floating-point matrices into exact 64-bit integers (int64) before summing across partitions.",
                "Because standard floating-point addition depends on grouping order, fixed-point int64 summation guarantees exact bit-for-bit identical Fréchet means regardless of worker count or partition order.",
            ),
            (
                "Distributed Systems & Edge Computing",
                "Condition-Partitioned Snappy Parquet",
                "Columnar binary storage compressed with Snappy and physically organized into condition folders (eyes_closed vs. eyes_open).",
                "Persists spectral, microstate, and 61x61 SPD upper-triangle vectors once so 10-fold Nested MLlib CV reads cached manifolds directly without re-filtering raw EEG.",
            ),
            (
                "Distributed Systems & Edge Computing",
                "Zero-GC Native Rust & Peak RSS Memory",
                "Compiled Rust runs directly on hardware without a virtual machine or garbage-collection pauses; Peak RSS (Resident Set Size) measures maximum physical RAM consumed.",
                "Our zero-dependency Rust engine matches Python/SciPy within <= 1e-5 L2 error while running in 5.19 ms median latency and cutting peak RAM by 15.55x (58.7 MB vs. 912 MB).",
            ),
            (
                "ML, Psychometrics & Statistics",
                "Nested Subject-Wise Cross-Validation",
                "A two-layer evaluation protocol (outer test loop + inner hyperparameter tuning loop) that keeps all windows from any single person strictly in one split.",
                "Prevents temporal autocorrelation between adjacent 2-second EEG epochs from leaking a participant's identity across train, tuning, and test sets.",
            ),
            (
                "ML, Psychometrics & Statistics",
                "Subject-Level Permutation Testing & Holm-Bonferroni Correction",
                "Shuffling true labels strictly at the unique participant level 1,000 times to build a chance null distribution, followed by step-down p-value adjustment across multiple hypotheses.",
                "Proves our ROC-AUC scores beat chance rigorously and prevents false discoveries across multiple Jungian trait axes (E/I, T/F, N/S) and 5 feature modalities.",
            ),
        ]

        def_cards_html = "".join(
            f"""
            <details class="def-card rounded-xl border border-slate-200 bg-slate-50/80 p-4" data-search="{(cat + ' ' + term + ' ' + plain + ' ' + usage).lower()}" open>
              <summary class="cursor-pointer flex flex-wrap items-center justify-between gap-2">
                <span class="font-bold text-slate-900 text-sm md:text-base">{term}</span>
                <span class="px-2 py-0.5 rounded bg-indigo-100 text-indigo-800 text-[11px] font-bold uppercase">{cat}</span>
              </summary>
              <div class="mt-2.5 pt-2.5 border-t border-slate-200 space-y-1.5 text-sm text-slate-700 leading-relaxed">
                <p><strong class="text-slate-900">Plain Meaning:</strong> {plain}</p>
                <p><strong class="text-emerald-800">How We Use It Here:</strong> {usage}</p>
              </div>
            </details>
            """
            for cat, term, plain, usage in definitions_data
        )

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>COMP 851 Final Presentation Script &amp; Teleprompter Guide | Corey McMillan</title>
  <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-100 text-slate-900 min-h-screen font-sans">

  <!-- STICKY PRESENTER CONTROL BAR -->
  <header class="sticky top-0 z-30 bg-slate-900 text-white border-b-4 border-amber-400 shadow-md">
    <div class="max-w-5xl mx-auto px-5 py-3 flex flex-wrap items-center justify-between gap-3">
      <div>
        <div class="text-[11px] uppercase tracking-wider text-amber-300 font-bold">NCAT COMP 851 &bull; Spoken Presentation Guide (Zero Slide-Reading)</div>
        <div class="text-sm md:text-base font-bold">Distributed Neuro-Psychometric Big Data Analytics | Corey McMillan</div>
      </div>
      <div class="flex items-center gap-2 text-xs">
        <span id="timer-display" class="px-3 py-1.5 rounded-lg bg-slate-800 font-mono font-bold text-emerald-400">00:00</span>
        <button id="btn-timer" class="px-3 py-1.5 rounded-lg bg-amber-400 text-slate-950 font-bold hover:bg-amber-300">Start Timer</button>
        <button id="btn-reset" class="px-2.5 py-1.5 rounded-lg bg-slate-700 hover:bg-slate-600 font-semibold">Reset</button>
        <button id="btn-focus" class="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 font-bold">Focus Mode: OFF</button>
        <a href="#definitions-section" class="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 font-bold">Definitions (14)</a>
      </div>
    </div>
  </header>

  <main class="max-w-5xl mx-auto px-5 py-8 space-y-6">

    <!-- DELIVERY COACHING BANNER -->
    <section class="bg-white rounded-2xl border border-slate-200 p-6 grid grid-cols-1 md:grid-cols-3 gap-4 text-xs md:text-sm">
      <div class="space-y-1">
        <div class="font-bold text-indigo-900 uppercase text-xs">1. Show Mastery (Don't Read!)</div>
        <p class="text-slate-600">Slides carry concise visual headlines only. Speak in your own voice using the conversational cues below and glance at slides only to gesture at charts.</p>
      </div>
      <div class="space-y-1">
        <div class="font-bold text-indigo-900 uppercase text-xs">2. Synchronized Click Pacing</div>
        <p class="text-slate-600">Every <code class="bg-slate-100 px-1 rounded">CLICK N</code> badge matches an animated one-by-one entrance in <code class="bg-slate-100 px-1 rounded">Course_851_Final_Presentation.pptx</code>. Total target runtime: <strong>12&ndash;13 minutes</strong>.</p>
      </div>
      <div class="space-y-1">
        <div class="font-bold text-indigo-900 uppercase text-xs">3. Quick Navigation &amp; Q&amp;A Lookup</div>
        <p class="text-slate-600">Toggle <strong>Focus Mode</strong> (<kbd class="px-1.5 py-0.5 bg-slate-100 border rounded">←</kbd> / <kbd class="px-1.5 py-0.5 bg-slate-100 border rounded">→</kbd>) or jump to the searchable <a href="#definitions-section" class="text-indigo-700 font-semibold underline">Key Terms &amp; Definitions</a> below during Q&amp;A.</p>
      </div>
    </section>

    <!-- FOCUS NAVIGATION CONTROLS -->
    <div id="focus-nav" class="hidden flex items-center justify-between bg-slate-900 text-white rounded-xl px-5 py-3">
      <button id="btn-prev" class="px-4 py-1.5 rounded-lg bg-slate-700 hover:bg-slate-600 text-xs font-bold">&larr; Previous Slide</button>
      <span id="focus-indicator" class="text-sm font-bold text-amber-300">Slide 1 / 13</span>
      <button id="btn-next" class="px-4 py-1.5 rounded-lg bg-amber-400 text-slate-950 hover:bg-amber-300 text-xs font-bold">Next Slide &rarr;</button>
    </div>

    <!-- SLIDE CARDS -->
    <div id="slides-container" class="space-y-6">
      {''.join(cards_html)}
    </div>

    <!-- KEY TERMS & TECHNICAL DEFINITIONS SECTION -->
    <section id="definitions-section" class="bg-white rounded-2xl shadow-sm border border-slate-200 p-6 md:p-8 space-y-5 scroll-mt-24">
      <div class="flex flex-col md:flex-row md:items-end justify-between gap-4 border-b border-slate-100 pb-4">
        <div>
          <span class="px-2.5 py-1 rounded-full bg-emerald-100 text-emerald-900 text-xs font-bold uppercase tracking-wider">Quick Q&amp;A Reference</span>
          <h2 class="text-xl md:text-2xl font-bold text-slate-900 mt-1.5">Key Terms &amp; Technical Definitions</h2>
          <p class="text-sm text-slate-600 mt-1">Plain-English explanations of specialized neuroscience, manifold geometry, statistics, and distributed systems terms and how each is used in this project.</p>
        </div>
        <input id="glossary-search" type="search" placeholder="Filter terms (e.g. non-Euclidean, Fréchet, ASR, Parquet)..." class="w-full md:w-80 rounded-xl border border-slate-300 px-3.5 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500" />
      </div>
      <div id="definitions-grid" class="grid grid-cols-1 md:grid-cols-2 gap-4">
        {def_cards_html}
      </div>
    </section>
  </main>

  <script>
    (function () {{
      let seconds = 0;
      let timerId = null;
      let focusMode = false;
      let currentSlide = 1;
      const cards = Array.from(document.querySelectorAll(".slide-card"));
      const timerDisplay = document.getElementById("timer-display");
      const btnTimer = document.getElementById("btn-timer");
      const btnReset = document.getElementById("btn-reset");
      const btnFocus = document.getElementById("btn-focus");
      const focusNav = document.getElementById("focus-nav");
      const focusIndicator = document.getElementById("focus-indicator");
      const glossarySearch = document.getElementById("glossary-search");
      const defCards = Array.from(document.querySelectorAll(".def-card"));

      glossarySearch.addEventListener("input", () => {{
        const q = glossarySearch.value.trim().toLowerCase();
        defCards.forEach((card) => {{
          const hay = card.getAttribute("data-search") || "";
          card.classList.toggle("hidden", q.length > 0 && !hay.includes(q));
        }});
      }});

      function fmt(s) {{
        const m = String(Math.floor(s / 60)).padStart(2, "0");
        const r = String(s % 60).padStart(2, "0");
        return m + ":" + r;
      }}

      btnTimer.addEventListener("click", () => {{
        if (timerId) {{
          clearInterval(timerId);
          timerId = null;
          btnTimer.textContent = "Resume";
        }} else {{
          timerId = setInterval(() => {{ seconds += 1; timerDisplay.textContent = fmt(seconds); }}, 1000);
          btnTimer.textContent = "Pause";
        }}
      }});

      btnReset.addEventListener("click", () => {{
        if (timerId) {{ clearInterval(timerId); timerId = null; }}
        seconds = 0;
        timerDisplay.textContent = "00:00";
        btnTimer.textContent = "Start Timer";
      }});

      function updateView() {{
        focusNav.classList.toggle("hidden", !focusMode);
        focusIndicator.textContent = "Slide " + currentSlide + " / " + cards.length;
        cards.forEach((c, idx) => {{
          c.classList.toggle("hidden", focusMode && (idx + 1 !== currentSlide));
        }});
      }}

      btnFocus.addEventListener("click", () => {{
        focusMode = !focusMode;
        btnFocus.textContent = "Focus Mode: " + (focusMode ? "ON" : "OFF");
        updateView();
      }});

      document.getElementById("btn-prev").addEventListener("click", () => {{
        if (currentSlide > 1) {{ currentSlide -= 1; updateView(); }}
      }});
      document.getElementById("btn-next").addEventListener("click", () => {{
        if (currentSlide < cards.length) {{ currentSlide += 1; updateView(); }}
      }});

      document.addEventListener("keydown", (e) => {{
        if (!focusMode) return;
        if (e.key === "ArrowRight" && currentSlide < cards.length) {{ currentSlide += 1; updateView(); }}
        if (e.key === "ArrowLeft" && currentSlide > 1) {{ currentSlide -= 1; updateView(); }}
      }});
    }})();
  </script>
</body>
</html>
"""
