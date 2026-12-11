"""The PDF of the report: totals, warnings, a table per group and per photo, the distributions, the annotated photos and
the method."""
import datetime
import io
from pathlib import Path

import matplotlib
import numpy as np
from fpdf import FPDF
from matplotlib.figure import Figure  # not pyplot: the report is made in a worker thread of the Qt app

FONTS = Path(matplotlib.get_data_path()) / "fonts/ttf"  # DejaVu: µ and the letters of the folder names
GROUPS = ("eutar", "heter")
GROUP_COLOURS = {"eutar": "#257de0", "heter": "#f47230"}
GROUP_NAMES = {"eutar": "Eutardigrada", "heter": "Heterotardigrada"}
TEXT, MUTED, DANGER = (31, 41, 51), (110, 118, 128), (180, 35, 24)
PANEL = (240, 243, 246)
MAX_PHOTOS_IN_CHART = 40  # above it only the table


def quartiles(series, digits=2):
    """'median (lower–upper quartile)'"""
    series = series.dropna()
    if len(series) == 0:
        return "–"
    lo, med, hi = series.quantile([0.25, 0.5, 0.75])
    return f"{med:.{digits}f} ({lo:.{digits}f}–{hi:.{digits}f})"


def figure_png(figure):
    png = io.BytesIO()
    figure.savefig(png, format="png", dpi=200)
    png.seek(0)
    return png


def shorten(text, n):
    return text if len(text) <= n else text[:n - 1] + "…"


class ReportPDF(FPDF):
    def __init__(self, df, photos, photo_images, settings, folder, icon_path):
        """df: the tardigrades of results.csv; photos: a row per photo (report.photo_summary); photo_images: the
        annotated photos (JPEG bytes, (width, height)) in the order of photos; settings: version, model,
        skeleton_prior, scale_method, spline"""
        super().__init__()
        self.df, self.photos, self.photo_images = df, photos, photo_images
        self.settings, self.folder, self.icon_path = settings, folder, icon_path
        self.add_font("DejaVu", "", str(FONTS / "DejaVuSans.ttf"))
        self.add_font("DejaVu", "B", str(FONTS / "DejaVuSans-Bold.ttf"))
        self.set_margins(12, 12, 12)
        self.set_auto_page_break(True, 16)
        matplotlib.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                                    "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})

    # ------------------------------------------------------------ page frame
    def settings_line(self):
        s = self.settings
        parts = [f"{datetime.date.today():%d %B %Y}"]
        if s.get("version"):
            parts.append(f"TarMass {s['version']}")
        if s.get("model"):
            prior = {True: ", skeleton prior on", False: ", skeleton prior off"}.get(s.get("skeleton_prior"), "")
            parts.append(f"{s['model']}{prior}")
        if s.get("scale_method"):
            parts.append(f"scale: {s['scale_method']}")
        parts.append(f"spline: {s.get('spline', 'quadratic')}")
        return " · ".join(parts)

    def header(self):
        self.image(str(self.icon_path), 12, 9, 10)
        self.set_text_color(*TEXT)
        self.set_font("DejaVu", "B", 14)
        self.set_xy(25, 9.5)
        self.cell(0, 8, "TarMass – biomass report")
        self.set_font("DejaVu", "", 7.5)
        self.set_text_color(*MUTED)
        self.set_xy(25, 17)
        self.cell(0, 4, self.settings_line())
        self.set_draw_color(220, 224, 228)
        self.line(12, 24, 198, 24)
        self.set_text_color(*TEXT)
        self.set_y(28)

    def footer(self):
        self.set_y(-12)
        self.set_font("DejaVu", "", 7)
        self.set_text_color(*MUTED)
        self.cell(150, 6, shorten(f"Folder: {self.folder}", 110))
        self.cell(0, 6, f"Page {self.page_no()}/{{nb}}", align="R")

    def heading(self, text):
        self.set_font("DejaVu", "B", 11)
        self.set_text_color(*TEXT)
        self.cell(0, 7, text, new_x="LMARGIN", new_y="NEXT")

    def note(self, text):
        self.set_font("DejaVu", "", 7)
        self.set_text_color(*MUTED)
        self.multi_cell(0, 3.5, text, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(*TEXT)
        self.ln(2)

    def table(self, header, rows, widths, warn_rows=()):
        aligns = ["L"] + ["R"] * (len(header) - 1)
        self.set_draw_color(220, 224, 228)
        self.set_fill_color(*PANEL)
        self.set_font("DejaVu", "B", 7.5)
        for text, w, a in zip(header, widths, aligns):
            self.cell(w, 6, text, border="B", align=a, fill=True)
        self.ln()
        self.set_font("DejaVu", "", 7.5)
        for n, row in enumerate(rows):
            self.set_text_color(*(DANGER if n in warn_rows else TEXT))
            for text, w, a in zip(row, widths, aligns):
                self.cell(w, 5.2, str(text), border="B", align=a)
            self.ln()
        self.set_text_color(*TEXT)
        self.ln(2)

    # ------------------------------------------------------------ content
    def key_numbers(self):
        df, photos = self.df, self.photos
        measured_photos = int((photos["measured"] > 0).sum()) if len(photos) else 0
        detected = int(photos["detected"].sum()) if len(photos) else len(df)
        cards = [("Photos", f"{len(photos)}", f"{measured_photos} with measurements"),
                 ("Tardigrades", f"{len(df)}", f"measured of {detected} detected"),
                 ("Total biomass", f"{df['biomass'].sum():.2f} µg", "of the measured tardigrades"),
                 ("Biomass of a tardigrade", f"{df['biomass'].median():.2f} µg", "median")]
        x, y = 12, self.get_y()
        for title, value, sub in cards:
            self.set_fill_color(*PANEL)
            self.rect(x, y, 44, 20, style="F")
            for dy, size, style, colour, text in ((2, 7.5, "", MUTED, title), (7, 13, "B", TEXT, value),
                                                  (14, 7, "", MUTED, sub)):
                self.set_xy(x + 3, y + dy)
                self.set_font("DejaVu", style, size)
                self.set_text_color(*colour)
                self.cell(39, 5, text)
            x += 47.3
        self.set_text_color(*TEXT)
        self.set_y(y + 24)

    def warnings(self):
        photos = self.photos
        messages = []
        if len(photos):
            no_scale = photos[photos["scale_um"].isna()]
            if len(no_scale):
                messages.append(f"{len(no_scale)} photo(s) without a scale bar are not measured and not in the "
                                f"totals: {shorten(', '.join(no_scale['photo']), 300)}. Mark the scale in Correction "
                                f"and measure again.")
            unmeasured = int((photos["detected"] - photos["measured"])[photos["scale_um"].notna()].sum())
            if unmeasured:
                messages.append(f"{unmeasured} detected tardigrade(s) could not be measured (keypoints too close "
                                f"together) and are not in the totals: 'not measured' on the photos.")
        suspect = int(self.df["suspect"].fillna(False).astype(bool).sum())
        if suspect:
            messages.append(f"{suspect} skeleton(s) have unusual proportions ('check' on the photos): check them "
                            f"in Correction.")
        if not messages:
            return
        self.set_fill_color(254, 243, 242)
        self.set_draw_color(*DANGER)
        self.set_text_color(*DANGER)
        self.set_font("DejaVu", "B", 8)
        self.multi_cell(0, 4.5, "\n".join(messages), border=1, fill=True, padding=2, new_x="LMARGIN",
                        new_y="NEXT")
        self.set_text_color(*TEXT)
        self.ln(3)

    def per_group(self):
        self.heading("Per group")
        rows = []
        for group in GROUPS:
            part = self.df[self.df["group"] == group]
            rows.append([GROUP_NAMES[group], len(part), f"{part['biomass'].sum():.2f}", quartiles(part["length"], 0),
                         quartiles(part["width"], 0), quartiles(part["biomass"])])
        df = self.df
        rows.append(["All", len(df), f"{df['biomass'].sum():.2f}", quartiles(df["length"], 0),
                     quartiles(df["width"], 0), quartiles(df["biomass"])])
        self.table(["", "n", "biomass [µg]", "length [µm]", "width [µm]", "biomass / tardigrade [µg]"], rows,
                   [32, 12, 24, 38, 34, 46])
        self.note("Length, width and biomass of a tardigrade: median (lower–upper quartile); the distributions are "
                  "skewed, so the median describes a typical tardigrade better than the mean. Every value is in "
                  "results.csv.")

    def distributions(self):
        self.heading("Distributions")
        figure = Figure(figsize=(7.2, 2.4))
        axes = figure.subplots(1, 3)
        for ax, (column, label, log) in zip(axes, (("length", "body length [µm]", False),
                                                   ("width", "body width [µm]", False),
                                                   ("biomass", "biomass [µg]", True))):
            data = self.df[column].dropna()
            data = data[data > 0] if log else data
            if data.empty:
                continue
            lo, hi = data.min(), data.max()
            if hi <= lo:
                hi = lo * 1.01 + 1e-9
            bins = np.logspace(np.log10(lo), np.log10(hi), 16) if log else np.linspace(lo, hi, 16)
            for group in GROUPS:
                part = data[self.df.loc[data.index, "group"] == group]
                if len(part):
                    ax.hist(part, bins=bins, color=GROUP_COLOURS[group], edgecolor="white", linewidth=1,
                            label=f"{GROUP_NAMES[group]} ({len(part)})")
            if log:
                ax.set_xscale("log")
            ax.set_xlabel(label)
        axes[0].set_ylabel("tardigrades")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
        figure.tight_layout(rect=(0, 0, 1, 0.88))
        self.image(figure_png(figure), w=186)
        self.ln(2)

    def per_photo(self):
        photos = self.photos
        if photos.empty:
            return
        self.add_page()
        self.heading("Per photo")
        rows, warn = [], []
        for n, (_, p) in enumerate(photos.iterrows()):
            has_scale = np.isfinite(p["scale_um"])
            if not has_scale:
                warn.append(n)
            rows.append([shorten(p["photo"], 34), f"{p['scale_um']:g} µm" if has_scale else "not found",
                         f"{p['um_per_px']:.2f}" if has_scale else "–", f"{p['measured']}/{p['detected']}",
                         p["eutar"], p["heter"], f"{p['biomass_ug']:.2f}" if p["measured"] else "–",
                         p["suspect"] or ""])
        self.table(["photo", "scale", "µm / px", "measured", "Eu", "Het", "biomass [µg]", "check"], rows,
                   [62, 22, 17, 20, 12, 12, 26, 15], warn)
        self.note("Also in report/summary_per_photo.csv.")

        measured = photos[photos["measured"] > 0]
        if 0 < len(measured) <= MAX_PHOTOS_IN_CHART:
            figure = Figure(figsize=(7.2, 0.8 + 0.22 * len(measured)))
            ax = figure.subplots()
            names = [shorten(name, 34) for name in measured["photo"]]
            left = np.zeros(len(measured))
            for group in GROUPS:
                values = np.array([self.df[(self.df["img_path"].map(lambda p: Path(p).name) == name)
                                           & (self.df["group"] == group)]["biomass"].sum()
                                   for name in measured["photo"]])
                ax.barh(names, values, left=left, color=GROUP_COLOURS[group], label=GROUP_NAMES[group],
                        height=0.6, edgecolor="white", linewidth=1.5)
                left += values
            for y, value in enumerate(left):
                ax.text(value, y, f" {value:.2f}", va="center", fontsize=8)
            ax.invert_yaxis()
            ax.set_xlabel("biomass of the photo [µg]")
            figure.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=8)
            figure.tight_layout(rect=(0, 0, 1, 1 - 0.3 / (0.8 + 0.22 * len(measured))))
            self.image(figure_png(figure), w=186)

    def photos_pages(self):
        for n, (image, (width, height_px)) in enumerate(self.photo_images):
            if n % 2 == 0:
                self.add_page()
                self.heading("Photos" if n == 0 else "Photos (continued)")
            image.seek(0)
            height = min(118, 150 * height_px / width)
            self.image(image, h=height, x=105 - height * width / height_px / 2)
            self.ln(3)
        if self.photo_images:
            self.note("The number of a tardigrade is its id + 1 in results.csv. The full-size photos are in "
                      "report/images.")

    def method(self):
        self.add_page()
        self.heading("Method")
        self.set_font("DejaVu", "", 8.5)
        self.multi_cell(0, 4.6, (
            f"Detection and keypoints: {self.settings.get('model') or 'see the settings above'}. Each tardigrade has "
            "5 keypoints along the body axis (head to the end) and 2 at the ends of the width behind the third pair "
            "of legs.\n"
            f"Length: along a {self.settings.get('spline', 'quadratic')} spline through the axis keypoints. Width: "
            "the distance of the width keypoints. Both are converted to µm with the scale bar of the photo "
            "(bar value / bar length in pixels).\n"
            "Biomass (Hallas & Yeates 1972; Jennings 1976), with the length L, the width W and the density "
            "ρ = 1.04 g/cm³: Eutardigrada as a cylinder, m = L · π · (W/2)² · ρ; Heterotardigrada as a cone, "
            "m = (1/12) · L · π · W² · ρ.\n"
            "Not in the totals: the photos without a scale bar and the tardigrades whose keypoints could not be "
            "measured. Every measured tardigrade, with its class, detection score and µm per pixel, is in "
            "results.csv."), new_x="LMARGIN", new_y="NEXT")

    def generate(self):
        self.alias_nb_pages()
        self.add_page()
        self.key_numbers()
        self.warnings()
        self.per_group()
        self.distributions()
        self.per_photo()
        self.photos_pages()
        self.method()
