import io
import os
import string
from warnings import warn

import numpy as np
from matplotlib import cm, colors, font_manager
from matplotlib import pyplot as plt

try:
    from PIL import Image as PIL_Image
    from PIL import ImageDraw, ImageFont

    PIL_ok = True
except ImportError as e:
    PIL_ok = False

from .io import core_dataset
from .spaces import get_mapping, get_mask, get_morphometry
from .utils import save

GUESS_SEPARATE = {
    # masked
    (154786, 154560): ("onavg-ico128", True),
    (9675, 9666): ("onavg-ico32", True),
    (9519, 9506): ("fsavg-ico32", True),
    (9504, 9483): ("fslr-ico32", True),
    (38698, 38628): ("onavg-ico64", True),
    (38073, 38040): ("fsavg-ico64", True),
    (38018, 37943): ("fslr-ico64", True),
    (21779, 21731): ("onavg-ico48", True),
    (30153, 30079): ("fslr-ico57", True),
    (152, 151): ("onavg-ico4", True),
    (603, 607): ("onavg-ico8", True),
    (2417, 2414): ("onavg-ico16", True),
    # masked, legacy
    (9372, 9370): ("fsavg-ico32", True, "fsaverage"),
    # non-masked
    (10242, 10242): ("onavg-ico32", False),
    (40962, 40962): ("onavg-ico64", False),
    (23042, 23042): ("onavg-ico48", False),
    (32492, 32492): ("fslr-ico57", False),
    (162, 162): ("onavg-ico4", False),
    (642, 642): ("onavg-ico8", False),
    (2562, 2562): ("onavg-ico16", False),
}

GUESS_PARCELLATION_SEPARATE = {
    (180, 180): "HCP_MMP",
}

GUESS_PARCELLATION_COMBINED = {
    180: ("HCP_MMP", True),  # bilateral: same values for L and R homologs
    360: ("HCP_MMP", False),  # separate: L (0-179) and R (180-359)
}

GUESS_COMBINED = {
    # masked
    309346: ("onavg-ico128", True, [154786]),
    19341: ("onavg-ico32", True, [9675]),
    19025: ("fsavg-ico32", True, [9519]),
    18987: ("fslr-ico32", True, [9504]),
    77326: ("onavg-ico64", True, [38698]),
    76113: ("fsavg-ico64", True, [38073]),
    75961: ("fslr-ico64", True, [38018]),
    43510: ("onavg-ico48", True, [21779]),
    60232: ("fslr-ico57", True, [30153]),
    303: ("onavg-ico4", True, [152]),
    1210: ("onavg-ico8", True, [603]),
    4831: ("onavg-ico16", True, [2417]),
    # masked, legacy
    18742: ("fsavg-ico32", True, [9372], "fsaverage"),
    # non-masked
    20484: ("onavg-ico32", False, [10242]),
    81924: ("onavg-ico64", False, [40962]),
    46084: ("onavg-ico48", False, [23042]),
    64984: ("fslr-ico57", False, [32492]),
    324: ("onavg-ico4", False, [162]),
    1284: ("onavg-ico8", False, [642]),
    5124: ("onavg-ico16", False, [2562]),
}

PLOT_MAPPING = {}

NV128 = 128**2 * 10 + 2  # vertices per hemisphere on onavg-ico128


def parc_expand(
    values,
    which,
    bilateral=None,
    group="Q1-Q6_Related420",
    resample="overlap-8div",
):
    """Expand per-parcel values to onavg-ico128 vertex arrays.

    Parameters
    ----------
    values : array-like, shape (180,) or (360,)
        Per-parcel values. Interpretation depends on ``bilateral``.
    which : str
        Parcellation name, e.g. 'HCP_MMP'.
    bilateral : bool or None
        If True, the 180 values are used identically for both hemispheres.
        If False, the first 180 values are for L and the next 180 for R.
        If None, inferred from length: 180 → True, 360 → False.

    Returns
    -------
    ndarray of shape (NV128*2,), with NaN for unassigned/medial-wall vertices.
    """
    values = np.asarray(values)
    n = len(values)
    if bilateral is None:
        assert n in (180, 360), f"Expected 180 or 360 parcel values, got {n}"
        bilateral = n == 180

    out = []
    for i, lr in enumerate("lr"):
        fn = os.path.join(
            "onavg-ico128",
            "parcellations",
            which,
            f"{lr}h",
            group,
            f"{resample}_parc.npy",
        )
        parc_map = core_dataset.get(
            fn, on_missing="raise"
        )  # shape (NV128,), 1-indexed or -1
        vals = values if bilateral else values[i * 180 : (i + 1) * 180]
        vv = np.full((NV128,) + values.shape[1:], np.nan)
        valid = parc_map > 0
        vv[valid] = vals[parc_map[valid] - 1]
        out.append(vv)
    return np.concatenate(out, axis=0)


def unmask_and_upsample(values, space, mask, nn=True, parc=None, parc_kwargs=None):
    if parc is not None:
        return parc_expand(values, parc, **(parc_kwargs or {}))

    if space is None and mask is None:
        if isinstance(values, np.ndarray):
            if values.shape[0] in GUESS_PARCELLATION_COMBINED:
                which, bilateral = GUESS_PARCELLATION_COMBINED[values.shape[0]]
                return parc_expand(
                    values, which, bilateral=bilateral, **(parc_kwargs or {})
                )
            ret = GUESS_COMBINED[values.shape[0]]
            if len(ret) == 4:
                space, mask, boundary, flavor = ret
                mask_kwargs = {"flavor": flavor, "legacy": True}
            else:
                space, mask, boundary = ret
                mask_kwargs = {}
        elif isinstance(values, (tuple, list)):
            key = tuple(v.shape[0] for v in values)
            if key in GUESS_PARCELLATION_SEPARATE:
                return parc_expand(
                    np.concatenate(values, axis=0),
                    GUESS_PARCELLATION_SEPARATE[key],
                    **(parc_kwargs or {}),
                )
            ret = GUESS_SEPARATE[key]
            if len(ret) == 3:
                space, mask, flavor = ret
                mask_kwargs = {"flavor": flavor, "legacy": True}
            else:
                space, mask = ret
                mask_kwargs = {}
        else:
            raise TypeError(
                f"`values` has type `{type(values)}, " "which is not supported."
            )
    else:
        boundary = None

    ico = int(space.split("-ico")[1])
    nv = ico**2 * 10 + 2

    if mask is not None and mask is not False:
        use_mask = True
        if isinstance(mask, (tuple, list)) and all(
            [isinstance(_, np.ndarray) for _ in mask]
        ):
            masks = mask
        else:
            masks = [get_mask(lr, space, **mask_kwargs) for lr in "lr"]
    else:
        use_mask = False

    if isinstance(values, np.ndarray):
        if boundary is not None:
            values = np.array_split(values, boundary)
        elif use_mask:
            values = np.array_split(values, [masks[0].sum()])
        else:
            values = np.split(values, 2)

    new_values = []
    for v, lr in zip(values, "lr"):
        if use_mask:
            m = masks["lr".index(lr)]
            vv = np.full((nv,) + v.shape[1:], np.nan)
            vv[m] = v
        else:
            vv = v

        mapping = get_mapping(lr, space, "onavg-ico128", nn=nn)
        vv = mapping.T @ vv

        new_values.append(vv)

    new_values = np.concatenate(new_values, axis=0)
    return new_values


_GYRI_MASK = None


def _get_gyri_mask():
    global _GYRI_MASK
    if _GYRI_MASK is None:
        curv_l = get_morphometry("curv", "l", space="onavg-ico128")
        curv_r = get_morphometry("curv", "r", space="onavg-ico128")
        _GYRI_MASK = np.concatenate([curv_l, curv_r]) < 0
    return _GYRI_MASK


def to_color(values, cmap, vmax=None, vmin=None):
    if vmin is None:
        vmin = -vmax
    r = (values - vmin) / (vmax - vmin)
    r = np.clip(r, 0.0, 1.0)
    cmap = plt.get_cmap(cmap)
    c = cmap(r)
    return c


_GYRI_MASK = None


def _get_gyri_mask():
    global _GYRI_MASK
    if _GYRI_MASK is None:
        curv_l = get_morphometry("curv", "l", space="onavg-ico128")
        curv_r = get_morphometry("curv", "r", space="onavg-ico128")
        _GYRI_MASK = np.concatenate([curv_l, curv_r]) < 0
    return _GYRI_MASK


def prepare_data(
    values,
    space,
    mask,
    nn=True,
    cmap=None,
    vmax=None,
    vmin=None,
    alpha=None,
    return_scale=False,
    background_color=[1.0, 1.0, 1.0, 0.0],
    gyri_color=[0.8, 0.8, 0.8, 1.0],
    sulci_color=[0.6, 0.6, 0.6, 1.0],
    parc=None,
    parc_kwargs=None,
):
    values = unmask_and_upsample(
        values, space, mask, nn=nn, parc=parc, parc_kwargs=parc_kwargs
    )

    if cmap is not None:
        nan_mask = np.isnan(values)
        values = to_color(values, cmap, vmax, vmin)
        is_gyri = _get_gyri_mask()
        bg = np.where(is_gyri[:, np.newaxis], gyri_color, sulci_color)
        if alpha is not None:
            alpha = np.clip(alpha, 0.0, 1.0)
            alpha = unmask_and_upsample(alpha, space, mask, nn=nn)[:, np.newaxis]
            alpha[nan_mask] = 0.0
            values[:, :3] = values[:, :3] * alpha + bg[:, :3] * (1.0 - alpha)
        values[nan_mask] = bg[nan_mask]

    values = [
        values,
        [_[: values.shape[1]] for _ in [gyri_color, background_color]],
    ]
    values = np.concatenate(values, axis=0)

    if return_scale:
        norm = colors.Normalize(vmax=vmax, vmin=vmin, clip=True)
        scale = cm.ScalarMappable(norm=norm, cmap=cmap)
        return values, scale

    return values


def stack_images(images, vertical=True, offset=0, padding=0):
    widths = [_.size[0] for _ in images]
    heights = [_.size[1] for _ in images]
    if vertical:
        heights_ = np.array([offset] + heights)
        heights_[1:-1] += padding
        cum_heights = np.cumsum(heights_)
        new_img = PIL_Image.new("RGBA", (max(widths), cum_heights[-1]))
        for img, h in zip(images, cum_heights):
            new_img.paste(img, (0, h))
    else:
        widths_ = np.array([offset] + widths)
        widths_[1:-1] += padding
        cum_widths = np.cumsum(widths_)
        new_img = PIL_Image.new("RGBA", (cum_widths[-1], max(heights)))
        for img, w in zip(images, cum_widths):
            new_img.paste(img, (w, 0))
    return new_img


class Image:
    def __init__(self, img, scale=None, max_height=500):
        self.img = img
        self.scale = scale
        self.max_height = max_height

    @classmethod
    def from_file(cls, fn):
        img = PIL_Image.open(fn)
        return cls(img)

    @classmethod
    def stack(cls, images, vertical=True, offset=0, padding=0):
        images = [_.img if isinstance(_, Image) else _ for _ in images]
        img = stack_images(images, vertical=vertical, offset=offset, padding=padding)
        return cls(img)

    @classmethod
    def hstack(cls, images, offset=0, padding=0):
        return cls.stack(images, vertical=False, offset=offset, padding=padding)

    @classmethod
    def vstack(cls, images, offset=0, padding=0):
        return cls.stack(images, vertical=True, offset=offset, padding=padding)

    def add_above(self, others, offset=0, padding=0):
        if isinstance(others, Image):
            others = [others]
        return Image.vstack(others + [self], offset=offset, padding=padding)

    def add_below(self, others, offset=0, padding=0):
        if isinstance(others, Image):
            others = [others]
        return Image.vstack([self] + others, offset=offset, padding=padding)

    def add_left(self, others, offset=0, padding=0):
        if isinstance(others, Image):
            others = [others]
        return Image.hstack(others + [self], offset=offset, padding=padding)

    def add_right(self, others, offset=0, padding=0):
        if isinstance(others, Image):
            others = [others]
        return Image.hstack([self] + others, offset=offset, padding=padding)

    def title(self, title, size=70, offset=0):
        font = font_manager.findfont(font_manager.FontProperties())
        font = ImageFont.truetype(font, size)
        draw = ImageDraw.Draw(self.img)
        ss = string.ascii_letters + string.digits + string.punctuation
        if hasattr(draw, "textsize"):
            w = draw.textsize(title, font=font)[0]
            h = draw.textsize(ss, font=font)[1]
        else:
            bbox = draw.textbbox((0, 0), text=title, font=font)
            w = bbox[2] - bbox[0]
            bbox = draw.textbbox((0, 0), text=ss, font=font)
            h = bbox[3] - bbox[1]
        xy = ((self.img.size[0] - w) / 2, 0)

        title_img = PIL_Image.new("RGBA", (self.img.size[0], max(h - offset, 0)))
        self.img = stack_images([title_img, self.img], vertical=True)

        draw = ImageDraw.Draw(self.img)
        draw.text(
            xy,
            title,
            font=font,
            align="center",
            fill=(255, 255, 255, 127),
            stroke_width=3,
        )
        draw.text(
            xy,
            title,
            font=font,
            align="center",
            fill=(0, 0, 0, 255),
            stroke_width=0,
        )
        return self

    def colorbar(self, scale=None, **kwargs):
        scale = scale if scale is not None else self.scale
        if scale is None:
            raise ValueError("No scale provided for plotting colorbar.")

        dpi = 300
        if "bar_title" in kwargs:
            pix_size = (1728, 250)
            top, bottom = 0.75, 0.55
            fig, ax = plt.subplots(1, 1, figsize=[_ / dpi for _ in pix_size], dpi=dpi)
            ax.set_title(kwargs.pop("bar_title"))
        else:
            pix_size = (1728, 190)
            fig, ax = plt.subplots(1, 1, figsize=[_ / dpi for _ in pix_size], dpi=dpi)
            top, bottom = 0.99, 0.7
        plt.colorbar(
            scale, shrink=1, aspect=1, cax=ax, orientation="horizontal", **kwargs
        )
        fig.subplots_adjust(left=0.03, right=0.97, top=top, bottom=bottom)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=dpi, transparent=True)
        buffer.seek(0)
        cbar = PIL_Image.open(buffer)
        plt.close(fig=fig)
        self.img = stack_images([self.img, cbar], vertical=True)
        return self

    def _repr_png_(self):
        img = self.img
        if self.max_height is not None:
            if self.img.size[1] > self.max_height:
                width = self.max_height * self.img.size[0] // self.img.size[1]
                img = self.img.resize((width, self.max_height))
        bb = io.BytesIO()
        img.save(bb, format="png")
        bb = bb.getvalue()
        return bb
        # Alternatively, this displays the original image with specified width
        # img = IPythonImage(bb, format='png', width=width)
        # IPythonDisplay(img)

    def save(self, fn):
        save(fn, self.img)


def _draw_outline(img, pixel_to_vertex, labels, space, mask, parc, parc_kwargs, color, width):
    """Paint region borders on the rendered image ``img`` (H, W, 3 or 4). A border pixel is a pixel whose label differs from
    the pixel to its right or below; NaN-labelled (and background) pixels count as one 'no label' region, and a border is
    only drawn if at least one of the two sides has a label."""
    lab = np.asarray(unmask_and_upsample(np.asarray(labels, dtype=float), space, mask, nn=True, parc=parc, parc_kwargs=parc_kwargs))
    lab = np.concatenate([lab, [np.nan, np.nan]])                       # the gyri / background entries prepare_data appends
    L = lab[pixel_to_vertex]
    L = np.where(np.isnan(L), -np.inf, L)                               # no label
    edge = np.zeros(L.shape, bool)
    dx = (L[:, 1:] != L[:, :-1]) & ((L[:, 1:] > -np.inf) | (L[:, :-1] > -np.inf))
    dy = (L[1:] != L[:-1]) & ((L[1:] > -np.inf) | (L[:-1] > -np.inf))
    edge[:, 1:] |= dx
    edge[1:] |= dy
    if width > 1:                                                       # widen by one pixel per extra unit of width
        from scipy.ndimage import binary_dilation

        edge = binary_dilation(edge, iterations=int(width) - 1)
    img = img.copy()
    c = np.asarray(color, dtype=float)
    img[edge, : len(c)] = c[: img.shape[-1]]
    if img.shape[-1] == 4 and len(c) == 3:
        img[edge, 3] = 1.0
    return img


def brain_plot(
    values,
    cmap=None,
    vmax=None,
    vmin=None,
    alpha=None,
    space=None,
    mask=None,
    surf_type="inflated",
    nn=True,
    return_scale=False,
    background_color=[1.0, 1.0, 1.0, 0.0],
    gyri_color=[0.8, 0.8, 0.8, 1.0],
    sulci_color=[0.6, 0.6, 0.6, 1.0],
    colorbar=True,
    output=None,
    scale=None,
    title=None,
    title_size=70,
    fn=None,
    parc=None,
    parc_kwargs=None,
    outline=None,
    outline_color=(0.0, 0.0, 0.0),
    outline_width=1,
    **kwargs,
):
    """Plot vertex values on the 2D brain image.

    ``outline`` draws region borders on top of the map. It is a label array in the same vertex space as ``values``
    (e.g. a parcellation from ``nb.parcellation``, one integer per vertex; with ``parc`` the labels are per parcel, like
    ``values``). A line is drawn wherever neighbouring pixels belong to different labels, so every region of the
    parcellation gets a border. NaN means "no label": borders are drawn between a label and NaN but not between two NaN
    pixels. To outline only some regions, set the labels of the others to NaN (or give one label per group).
    ``outline_color`` is RGB(A) in 0-1. ``outline_width`` sets the line thickness: the line is
    ``2 * outline_width - 1`` pixels wide at the rendered resolution (1, 3, 5, ...).
    """
    if output is None and fn is None:
        output = "pillow"

    assert surf_type in [
        "inflated",
        "pial",
        "midthickness",
        "white",
    ], f"Surface type '{surf_type}' is not recognized."

    if isinstance(values, np.ndarray):
        cat = values
    elif isinstance(values, (tuple, list)):
        cat = np.concatenate(values, axis=0)
    else:
        raise TypeError(
            "Expected `values` to be a numpy array or a list/"
            f"tuple of numpy arrays. Got {type(values)}."
        )
    ndim = cat.ndim
    percentiles = np.nanpercentile(cat, [1, 99])
    max_, min_ = np.nanmax(cat), np.nanmin(cat)

    if ndim not in [1, 2]:
        raise ValueError(f"Expected `values` to be 1D or 2D. Got {ndim}D.")
    if ndim == 1:
        if cmap is None:
            cmap = "viridis"
        if vmax is None:
            vmax = percentiles[1]
        if vmin is None:
            vmin = percentiles[0]
    elif ndim == 2:
        if max_ > 1 or min_ < 0:
            raise ValueError("Expected `values` to be in [0, 1] when it's 2D.")
        if cat.shape[1] not in [3, 4]:
            raise ValueError(
                "Expected `values` to have 3 or 4 columns (RGB "
                f"or RGBA). Got {cat.shape[1]} columns."
            )

    if scale is None:
        need_scale = return_scale or colorbar
    else:
        need_scale = False

    ret = prepare_data(
        values,
        space,
        mask,
        nn=nn,
        cmap=cmap,
        vmax=vmax,
        vmin=vmin,
        alpha=alpha,
        return_scale=need_scale,
        background_color=background_color,
        gyri_color=gyri_color,
        sulci_color=sulci_color,
        parc=parc,
        parc_kwargs=parc_kwargs,
    )
    if need_scale:
        prepared_values, scale = ret
    else:
        prepared_values = ret

    if surf_type not in PLOT_MAPPING:
        mapping = core_dataset.get(
            os.path.join("2d_plotting_data", f"onavg-ico128_to_{surf_type}_image.npy"),
            on_missing="raise",
        )
        PLOT_MAPPING[surf_type] = mapping

    img = prepared_values[PLOT_MAPPING[surf_type]]

    if outline is not None:
        img = _draw_outline(
            img, PLOT_MAPPING[surf_type], outline, space, mask, parc, parc_kwargs, outline_color, outline_width
        )

    if output == "raw":
        if return_scale:
            return img, scale
        return img

    img = np.round(img * 255.0).astype(np.uint8)
    if not PIL_ok:
        warn(
            "Skipping conversion to `PIL.Image` because `Pillow` is not "
            "installed. You can install it with `pip install Pillow`."
        )
        if return_scale:
            return img, scale
        return img

    img = PIL_Image.fromarray(img)
    img = Image(img)
    if title is not None:
        img = img.title(title, size=title_size)
    if colorbar:
        img = img.colorbar(scale, **kwargs)

    if fn is not None:
        img.save(fn)

    if return_scale:
        return img, scale
    return img
