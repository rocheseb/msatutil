import argparse
import re
from datetime import datetime
from pathlib import Path, PosixPath
from typing import Callable, Optional

import geopandas as gpd
import geoviews as gv
import holoviews as hv
import pandas as pd
import reverse_geocode
from bokeh.embed import file_html
from bokeh.models import (
    BoxSelectTool,
    Button,
    Column,
    ColumnDataSource,
    CustomJS,
    DateRangeSlider,
    Div,
    GlyphRenderer,
    HoverTool,
    InlineStyleSheet,
    NumericInput,
    Row,
    Select,
    TabPanel,
    Tabs,
    TapTool,
    TextInput,
)
from bokeh.plotting import figure
from bokeh.resources import CDN
from geoviews.element import WMTS
from pystac_client import Client
from shapely.affinity import translate

from msatutil.msat_dset import gs_list
from msatutil.msat_gdrive import get_file_link

gv.extension("bokeh")

GOOGLE_IMAGERY = WMTS("https://mt1.google.com/vt/lyrs=s&x={X}&y={Y}&z={Z}", name="GoogleImagery")


def offset_duplicate_geometries(gdf: gpd.GeoDataFrame, offset: float = 0.00001) -> gpd.GeoDataFrame:
    """
    Bokeh uses geometries as keys so if there are duplicate polygons only 1 will be retained
    This slightly offset duplicate polygons to avoid the issue.

    Inputs:
        gdf (gpd.GeoDataFrame): input dataframe
        offset (float): coordinates offset to add
    """
    gdf = gdf.copy()
    dupe_mask = gdf.duplicated(subset=["geometry"], keep="first")
    gdf.loc[dupe_mask, "geometry"] = gdf.loc[dupe_mask, "geometry"].apply(
        lambda geom: translate(geom, xoff=offset, yoff=offset)
    )
    return gdf


def is_version_higher(version: str, min_version: str) -> bool:
    """
    Check if a version string is higher than a minimum version

    Inputs:
        version (str): version string with optional 'v' prefix and partial components
                       e.g. "v1", "v1.12", "v1.12.3"
        min_version (str): minimum version string e.g. "1", "1.2", "1.2.3"
    Outputs:
        (bool): True if version >= min_version, False otherwise
    Raises:
        ValueError: if version or min_version are not in the expected format
    """
    pattern = r"v?(\d+)(?:\.(\d+)(?:\.(\d+))?)?"

    v_match = re.fullmatch(pattern, version)
    m_match = re.fullmatch(pattern, min_version)

    if not v_match:
        raise ValueError(f"version '{version}' must be in format 'vX[.Y[.Z]]'")
    if not m_match:
        raise ValueError(f"min_version '{min_version}' must be in format 'X[.Y[.Z]]'")

    v_parts = tuple(int(x) if x is not None else 0 for x in v_match.groups())
    m_parts = tuple(int(x) if x is not None else 0 for x in m_match.groups())

    return v_parts >= m_parts


def extract_timestamp(text: str, case_a: bool = False) -> Optional[str]:
    """
    Get a YYYYMMDDTHHMMSS timestamp from a string

    Inputs:
        text (str): input text to match
        case_a (bool): if True, search for YYYY/MM/DD
    Outputs:
        (Optional[str]): the timestamp (or None)
    """
    if "_L0_" in text or case_a:
        match = re.search(r"\d{4}/\d{2}/\d{2}", text)
        match_id = 0
        time_fmt = "%Y/%m/%d"
    else:
        match = re.search(r"(\d{8}T\d{6})", text)
        match_id = 1
        time_fmt = "%Y%m%dT%H%M%S"
    if match:
        return pd.to_datetime(datetime.strptime(match.group(match_id), time_fmt), format=time_fmt)
    return None


def extract_version(text: str) -> Optional[str]:
    """
    Extract a version string from a pattern "vXXYYYZZZ" (zero-padded)

    Inputs:
        text (str): input string containing the version pattern e.g. "abc_v010002003_xyz"
    Outputs:
        (Optional[str]): version string in format "X.Y.Z" or None if not found
    """
    match = re.search(r"v(\d{2})(\d{3})(\d{3})", text)
    if not match:
        return None

    x, y, z = (int(g) for g in match.groups())
    return f"{x}.{y}.{z}"


def derive_L2_html_path(
    l2pp_file_path: str, target_id: int, collection_id: str, processing_id: int, **kwargs
) -> str:
    """
    Return the qaqc html path corresponding to a L2 post-processed file

    Input:
        l2pp_file_path (str): path to the L2 post-processed file
    Ouputs:
        html_file_path (str): path to the L2 qaqc file
    """
    l2pp_file_path = Path(l2pp_file_path)
    try:
        html_file_path = Path(
            gs_list(gs_posixpath_to_str(l2pp_file_path.parent / "qaqc"), "*html")[0]
        )
    except IndexError:
        html_file_path = f"No QAQC found for t{target_id} c{collection_id} p{processing_id}"

    return gs_posixpath_to_auth_url(html_file_path)


def derive_L4_html_path(data_bucket_path: str, html_bucket: str, target_id: int, **kwargs) -> str:
    """
    Return the html path corresponding to a L4 .nc data file
    This will assume each data file has an existing corresponding html file.

    Input:
        data_bucket_path (str): path to the data file
        html_bucket (str): bucket path where the .html files are stored (start with gs://)
        target_id (int): target ID number
    Ouputs:
        html_file_path (str): path to the .html file
    """
    data_bucket_path = Path(data_bucket_path)

    image_file_path = (
        Path(html_bucket) / f"t{target_id}_{data_bucket_path.name.replace('.nc', '.html')}"
    )

    return gs_posixpath_to_auth_url(image_file_path)


def derive_image_path(data_bucket_path: str, image_bucket: str, target_id: int, **kwargs) -> str:
    """
    Return the image path corresponding to a .nc data file
    This will assume each data file has an existing corresponding image file.

    Input:
        data_bucket_path (str): path to the data file
        image_bucket (str): bucket path where the images are stored (start with gs://)
        target_id (int): target ID number
    Ouputs:
        image_file_path (str): path to the image file
    """
    data_bucket_path = Path(data_bucket_path)

    image_file_path = (
        Path(image_bucket) / f"t{target_id}_{data_bucket_path.name.replace('.nc','.png')}"
    )

    return gs_posixpath_to_auth_url(image_file_path)


def derive_image_drive_link(
    data_bucket_path: str,
    service_account_file: str,
    google_drive_id: str,
    target_id: int,
    **kwargs,
) -> str:
    """
    Get google drive link for the given
    Input:
        data_bucket_path (str): path to the data file
        service_account_file (str): full path to the Google Drive API service account file
        google_drive_id (str): Google Drive folder ID, must have been shared with the service account
        target_id (int): target ID number
    Outputs:
        image_link (str): link to the image on the Google Drive
    """
    data_bucket_path = Path(str(data_bucket_path).rstrip())
    image_name = f"t{target_id}_{data_bucket_path.name.replace('.nc', '.png')}"

    image_link = get_file_link(service_account_file, google_drive_id, image_name)

    return image_link


def gs_posixpath_to_str(p: PosixPath, **kwargs) -> str:
    """
    pathlib.Path turns // into / when doing str(p)
    This restore the gs://
    Inputs:
        p (PosixPath): pathlib.Path object
    Outputs:
        (str): the gas path as a string
    """

    return str(p).rstrip().replace("gs:/", "gs://")


def gs_posixpath_to_auth_url(p: PosixPath, **kwargs) -> str:
    """
    Convert the given gs:// path to an authenticated URL
    Inputs:
        p (PosixPath): pathlib.Path object
    Outputs:
        (str): the authenticated URL
    """
    return gs_posixpath_to_str(p).replace("gs://", "https://storage.cloud.google.com/")


import operator
from datetime import datetime, date, time, timezone
from typing import Any, Callable, Optional

_DATETIME_KEYS = {"datetime", "start_datetime", "end_datetime", "created", "updated"}

_OPS: dict[str, Callable[[Any, Any], bool]] = {
    "==": operator.eq, "eq": operator.eq,
    "!=": operator.ne, "ne": operator.ne,
    ">":  operator.gt, "gt": operator.gt,
    ">=": operator.ge, "ge": operator.ge,
    "<":  operator.lt, "lt": operator.lt,
    "<=": operator.le, "le": operator.le,
    "in":      lambda a, b: a in b,
    "not in":  lambda a, b: a not in b,
    "between": lambda a, b: b[0] <= a <= b[1],   # inclusive
    "contains":   lambda a, b: b in a,
    "startswith": lambda a, b: str(a).startswith(b),
}
_COLLECTION_OPS = {"in", "not in", "between"}


def _to_dt(x) -> datetime:
    if isinstance(x, str):
        x = datetime.fromisoformat(x.replace("Z", "+00:00"))
    elif isinstance(x, date) and not isinstance(x, datetime):
        x = datetime.combine(x, time.min)
    if x.tzinfo is None:  # naive -> assume UTC
        x = x.replace(tzinfo=timezone.utc)
    return x


def _coerce(x, like, as_dt=False):
    """Convert x (usually a string from STAC) to the type of `like`."""
    if as_dt or isinstance(like, (datetime, date)):
        return _to_dt(x)
    if isinstance(like, bool):  # must come before int (bool is an int subclass)
        return x.strip().lower() in ("true", "1", "yes") if isinstance(x, str) else bool(x)
    if isinstance(like, (int, float)):
        return float(x)
    if isinstance(like, str):
        return str(x)
    return x


def _normalize_property_filters(property_filters: Optional[dict]) -> list:
    """
    Accepted forms for each key:
        {"qaqc_status": "pass"}                                   # bare value -> ==
        {"Cloud_fraction": ("<", 0.5)}                            # single (op, value)
        {"start_datetime": [(">=", d0), ("<", d1)]}               # several conditions (AND)
        {"target_id": ("in", [41, 42])}
        {"processor_version": (my_func, ref)}                     # callable(prop_value, ref) -> bool
    Returns list of (key, op_name, op_func, ref).
    """
    conds = []
    for key, spec in (property_filters or {}).items():
        if isinstance(spec, list):
            specs = spec
        elif (
            isinstance(spec, tuple) and len(spec) == 2
            and (callable(spec[0]) or (isinstance(spec[0], str) and spec[0] in _OPS))
        ):
            specs = [spec]
        else:
            specs = [("==", spec)]

        for op, ref in specs:
            if callable(op):
                conds.append((key, getattr(op, "__name__", "custom"), op, ref))
            elif op in _OPS:
                conds.append((key, op, _OPS[op], ref))
            else:
                raise ValueError(f"Unknown operator {op!r} for property {key!r}. "
                                 f"Valid: {sorted(_OPS)} or a callable.")
    return conds


def _passes_property_filters(props: dict, conds: list) -> bool:
    for key, op_name, op, ref in conds:
        val = props.get(key)
        if val is None:          # missing property -> item is excluded
            return False
        try:
            if op_name in _OPS and not callable(op_name):  # built-in op: coerce types
                as_dt = key in _DATETIME_KEYS
                if op_name in _COLLECTION_OPS:
                    like = next(iter(ref))
                    ref_c = [_coerce(r, like, as_dt) for r in ref]
                    val_c = _coerce(val, like, as_dt)
                elif op_name in ("contains", "startswith"):
                    ref_c, val_c = ref, val
                else:
                    ref_c, val_c = _coerce(ref, ref, as_dt), _coerce(val, ref, as_dt)
                ok = op(val_c, ref_c)
            else:                                           # custom callable: raw values
                ok = op(val, ref)
        except (ValueError, TypeError):
            return False         # un-parsable value -> exclude
        if not ok:
            return False
    return True


def get_target_dict_from_stac(
    stac_catalog: Client,
    stac_collection: str,
    func: Callable = gs_posixpath_to_str,
    limit: int = 5000,
    max_flagged_fraction: float = 1,
    asset_key: Optional[str] = None,
    images: bool = False,
    min_version: Optional[str] = None,
    property_filters: Optional[dict] = None,
    **kwargs,
) -> dict:
    """
    Build the dictionary of collections from the STAC database

    Inputs:
        stac_catalog (str): pystac_client.client.Client object
        stac_collection (str): collection names to use
        limit(int): maximum number of items returned by the collection search
        max_flagged_fraction (float): only includes collections that have less than this flag fraction
        asset_key (Optional[str]): the stac asset name to use (defaults to the netcdf data file)
        images (bool): if True, change the default asset_dict
        min_version (Optional[str]): minimum version to include
        property_filters (Optional[dict]): {property: value | (op, value) | [(op, value), ...]}; all conditions must hold
    Outputs:
        d (dict): dictionary of collections only retaining the highest processing ID for each collection
    """
    conds = _normalize_property_filters(property_filters)
    items = [i for i in stac_catalog.search(collections=[stac_collection], limit=limit).items()]

    main_asset_dict = {
        "MethaneSAT_Level1b": "ch4",
        "MethaneSAT_Level2_post": "post_product",
        "MethaneSAT_Level3_regrid": "regrid",
        "MethaneSAT_Level4_area": "analysis",
        "MethaneSAT_Level4_area_twostep": "analysis",
    }
    if images:
        asset_dict = {
            "MethaneSAT_Level1b": "ch4_l1b_preview",
            "MethaneSAT_Level2_post": "qaqc_quicklook_image",
            "MethaneSAT_Level3_regrid": "quicklook_image",
            "MethaneSAT_Level4_area": "quicklook_image",
            "MethaneSAT_Level4_area_twostep": "quicklook_image",
        }
    else:
        asset_dict = main_asset_dict

    L2_flagged_fraction_dict = {}
    L2_pid_dict = {}
    if max_flagged_fraction < 1:
        if stac_collection == "MethaneSAT_Level2_post":
            L2_items = items
        else:
            # also read the L2_post collection to get the flagged fraction
            L2_items = [
                i
                for i in stac_catalog.search(
                    collections=["MethaneSAT_Level2_post"], limit=limit
                ).items()
            ]
        for it in L2_items:
            c = it.properties["collection_id"]
            p = int(it.properties["processing_id"])
            flagged_fraction = float(it.properties["CH4_flagged_fraction"])
            # use the flagged fraction from the most recent PID for each collect
            if p > L2_pid_dict.get(c, 0):
                L2_pid_dict[c] = p
                L2_flagged_fraction_dict[c] = flagged_fraction

    latest = {}   # (target_id, collection_id) -> (processing_id, item)
    for it in items:
        collection_name = it.collection_id
        t = int(it.properties["target_id"])
        c = it.properties["collection_id"]
        p = int(it.properties["processing_id"])

        # version check
        v = it.properties.get("processor_version")
        if v is None:
            v = extract_version(it.assets[main_asset_dict[collection_name]].href)
        if min_version is not None and not is_version_higher(v, min_version):
            continue

        # flagged fraction check
        if L2_flagged_fraction_dict.get(c, 1) > max_flagged_fraction:
            continue

        two_step_core = it.properties.get("two_step_core", False)

        # keep the highest PID per (target, collection);
        # on a tie, only replace if the new item is a two_step_core
        cur = latest.get((t, c))
        if cur is None:
            latest[(t, c)] = (p, it)
        else:
            old_p = cur[0]
            if p > old_p or (p == old_p and two_step_core):
                latest[(t, c)] = (p, it)

    d = {}
    for (t, c), (p, it) in latest.items():
        if not _passes_property_filters(it.properties, conds):
            continue
        asset = Path(it.assets[asset_key if asset_key else asset_dict[it.collection_id]].href)
        kwargs["target_id"] = t
        kwargs["collection_id"] = c
        kwargs["processing_id"] = p
        d.setdefault(t, {})[c] = {p: func(asset, **kwargs)}

    return d


def get_target_dict_from_file_list(
    file_list: str,
    func: Callable = gs_posixpath_to_str,
    min_version: Optional[str] = None,
    **kwargs,
) -> dict:
    """
    Parse a list of MSAT bucket paths and store them in a dictionary by target/collect/processing_id

    Inputs:
        file_list (str): full path to input file listing MSAT bucket paths
        func (Callable): function to apply on the paths to get the dict values
        min_version (Optional[str]): minimum version to include
        kwargs (dict): passed to func
    Outputs:
        d (dict): dictionary of targets by target/collect/processing_id
    """
    with open(file_list, "r") as fin:
        file_list = [Path(i.strip()) for i in fin.readlines()]
    is_L0 = "_L0_" in str(file_list[0])
    tindex = 3
    cindex = 5
    pindex = 6

    d = {}
    for i in file_list:
        if is_L0 and "MOS" in str(i):
            tindex = 3
            cindex = 7
            pindex = 8
        elif is_L0:
            tindex = 2
            cindex = 6
            pindex = 7

        t = int(i.parts[tindex].strip("t"))
        c = i.parts[cindex].strip("c")
        if is_L0:
            p = i.parts[pindex]
            if not p.startswith("v"):
                try:
                    p = int(re.search(r"(?i)po[-_](\d{4})", p).group(1))
                except Exception:
                    continue
        else:
            p = int(i.parts[pindex].strip("p"))
            if min_version is not None:
                v = extract_version(str(i))
                if not is_version_higher(v, min_version):
                    continue
        if t not in d:
            d[t] = {}
        if c not in d[t]:
            d[t][c] = {}
        # only keep the highest pid
        # if a processing exists, overwrite with the higher pid
        if d[t][c] != {}:
            old_p = list(d[t][c].keys())[0]
            if is_L0 and type(old_p) is str and type(p) is str and is_version_higher(old_p, p):
                # when both versions are "vX.Y.Z" and old_p is higher, keep it
                continue
            elif is_L0 and type(old_p) is str:
                # if only old_p is "vX.Y.Z", keep it
                continue
            elif is_L0 and type(p) is str:
                # if only p is "vX.Y.Z", update with p
                pass
            elif p < old_p:
                continue
            elif p == old_p and "interim" not in i.name:
                # for L4 files, keep the interim run if it exists
                continue
        kwargs["target_id"] = t
        kwargs["collection_id"] = c
        kwargs["processing_id"] = p
        d[t][c] = {p: func(i, **kwargs)}

    return d


def get_target_dict_from_images(
    file_list: str,
    public_bucket: Optional[str] = None,
    min_version: Optional[str] = None,
) -> dict:
    """
    Inputs:
        file_list (str): full path to input file listing MSAT bucket paths to images
        public_bucket (Optional[str]): use to generate links to a different bucket
        min_version (Optional[str]): minimum version to include
    Outputs:
        d (dict): dictionary of targets by target/collect/processing_id
    """
    with open(file_list, "r") as fin:
        file_list = [Path(i.strip()) for i in fin.readlines()]

    pattern = re.compile(
        r"^t(?P<target_id>\d+)"
        r"_(?P<platform>\w+)"
        r"_(?P<level>\w+)"
        r"_(?P<gridsize>\w+)"
        r"_c(?P<collection_id>[A-Za-z0-9]{8})"
        r"_p(?P<processing_id>\d+)"
        r"_v(?P<version>\d{8})"
        r"_(?P<start_time>\d{8}T\d{6})Z"
        r"_(?P<end_time>(?:\d{8}T)?\d{6})Z"
        r"(?:_(?P<tag>\w+))?"
        r"\.png$"
    )

    d = {}
    for i in file_list:
        match = pattern.match(i.name)
        t = int(match.group("target_id"))
        c = match.group("collection_id")
        p = int(match.group("processing_id"))
        if min_version is not None:
            v = extract_version(i)
            if not is_version_higher(v, min_version):
                continue
        if t not in d:
            d[t] = {}
        if c not in d[t]:
            d[t][c] = {}
        if d[t][c] != {}:
            old_p = list(d[t][c].keys())[0]
            if p < old_p:
                continue
        if public_bucket:
            file_link = str(Path("https://storage.cloud.google.com") / public_bucket / i.name)
        else:
            file_link = gs_posixpath_to_auth_url(i)
        d[t][c] = {p: file_link}

    return d


def get_country(lat: float, lon: float) -> Optional[str]:
    """
    Get the country corresponding to the given lat/lon

    Inputs:
        lat (float): latitude
        lon (float): longitude
    Outputs:
        country (Optional[str]): the country name
    """
    try:
        country = reverse_geocode.get((lat, lon))["country"]
    except Exception:
        country = None
    return country


def plot_polygons(
    gdf: gpd.GeoDataFrame,
    vdims,
    map_tools,
    base_map,
    hover_tooltips: list[tuple[str, str]],
    title: str,
):
    polygons = gv.Polygons(gdf, vdims=vdims)
    plot = base_map * polygons.opts(
        hv.opts.Polygons(
            tools=map_tools,
            active_tools=["pan", "wheel_zoom", "tap"],
            fill_color="fill_color",
            fill_alpha="fill_alpha",
            line_color="line_color",
            width=1100,
            height=800,
            hover_tooltips=hover_tooltips,
            title=title,
        )
    )
    bokeh_plot = hv.render(plot, backend="bokeh")
    bokeh_plot.sizing_mode = "stretch_both"

    poly_renderer = None
    for renderer in bokeh_plot.renderers:
        if isinstance(renderer, GlyphRenderer) and hasattr(renderer.glyph, "fill_alpha"):
            poly_renderer = renderer
            break
    if poly_renderer is None:
        raise Exception("Could not find the polygons")
    poly_source = poly_renderer.data_source

    return bokeh_plot, poly_source, poly_renderer


def make_msat_targets_map(
    infile: str,
    outfile: str,
    title: str = "MethaneSAT targets",
    stac_catalog: Optional[Client] = None,
    stac_collection: Optional[str] = None,
    max_flagged_fraction: float = 1,
    file_list: Optional[str] = None,
    image_bucket: Optional[str] = None,
    html_bucket: Optional[str] = None,
    google_drive_id: Optional[str] = None,
    service_account_file: Optional[str] = None,
    nhighlight: Optional[int] = None,
    public: bool = False,
    public_bucket: Optional[str] = None,
    min_version: Optional[str] = None,
    write: bool = True,
):
    """
    Read the list of targets from the infile geojson file

    Inputs:
        infile (str): input geojson file with all the target polygons
        outfile (str): full path to the output html file
        title (str): map title
        stac_catalog (Optional[Client]): pystac_client.client.Client object
        stac_collection (Optional[str]): stac collection name to build the target dictionary
        max_flagged_fraction (float): when using stac, only keeps collections with less flagged data
        file_list (Optional[str]): full path to list of data bucket files
        service_account_file (str): full path to the Google Drive API service account file
        google_drive_id (str): Google Drive folder ID, must have been shared with the service account
        service_account_file (str): full path to the service account file
        public (bool): if True, only link bucket images and only show targets with at least 1 collect
        public_bucket (Optional[str]): can be given to change the bucket file links
        write (bool): if True, write the html map file
    """
    gdf = gpd.read_file(infile)
    gdf = offset_duplicate_geometries(gdf)

    gdf["country"] = gdf.apply(
        lambda row: get_country(row["centroid_lat"], row["centroid_lon"]), axis=1
    )

    gdf.loc[gdf["type"] == "Oil And Gas", "default_color"] = "purple"
    gdf.loc[gdf["type"] == "Agriculture", "default_color"] = "green"
    gdf.loc[gdf["type"] == "CalVal", "default_color"] = "deepskyblue"

    gdf["fill_color"] = gdf["default_color"].copy()
    gdf["line_color"] = gdf["default_color"].copy()
    gdf["fill_alpha"] = 0.7
    gdf["default_alpha"] = gdf["fill_alpha"].copy()

    vdims = [
        "id",
        "name",
        "type",
        "fill_color",
        "default_color",
        "line_color",
        "fill_alpha",
        "default_alpha",
        "country",
    ]
    hover_tooltips = [
        ("Target ID", "@id"),
        ("Name", "@name"),
        ("Country", "@country"),
        ("Type", "@type"),
    ]

    map_tools = ["hover", "fullscreen", "tap"]
    if file_list is not None or stac_collection is not None:
        map_tools += ["box_select"]
        if public:
            td = get_target_dict_from_images(file_list, public_bucket, min_version=min_version)
        elif file_list is not None:  # prioritize file_list if given when also giving a stac address
            td = get_target_dict_from_file_list(file_list, min_version=min_version)
        elif stac_collection is not None:
            td = get_target_dict_from_stac(
                stac_catalog,
                stac_collection,
                max_flagged_fraction=max_flagged_fraction,
                min_version=min_version,
            )
        first_path = list(next(iter(next(iter(td.values())).values())).values())[0]
        is_L2 = "_L2_" in first_path
        is_L4 = "_L4_" in first_path
        do_html = is_L2 or is_L4
        vdims += ["ncollections", "collections"]
        hover_tooltips += [("# Collects", "@ncollections")]
        gdf["ncollections"] = 0
        gdf["collections"] = ""
        if not public:
            vdims += ["target_code"]
            hover_tooltips += [("target code", "@target_code")]
            gdf["target_code"] = "***"
        scatter_df_columns = [
            "File",
            "tid",
            "cid",
            "pid",
            "name",
            "country",
            "type",
        ]
        if do_html:
            gdf["html_files"] = ""
            vdims += ["html_files"]
            scatter_df_columns += ["html_file"]
            if is_L2 and file_list is not None:
                html_td = get_target_dict_from_file_list(
                    file_list,
                    derive_L2_html_path,
                    min_version=min_version,
                )
            elif is_L2 and stac_catalog:
                html_td = get_target_dict_from_stac(
                    stac_catalog,
                    stac_collection,
                    asset_key="qaqc_html_plots",
                    max_flagged_fraction=max_flagged_fraction,
                    func=gs_posixpath_to_auth_url,
                    min_version=min_version,
                )
            elif is_L4 and file_list is not None:
                html_td = get_target_dict_from_file_list(
                    file_list,
                    derive_L4_html_path,
                    html_bucket=html_bucket,
                    min_version=min_version,
                )
            elif is_L4 and stac_catalog:
                html_td = get_target_dict_from_stac(
                    stac_catalog,
                    stac_collection,
                    asset_key="qaqc_site",
                    func=lambda x, **kwargs: str(x).replace("https:/", "https://"),
                    max_flagged_fraction=max_flagged_fraction,
                    min_version=min_version,
                )
        if image_bucket is not None or stac_collection is not None:
            gdf["image_gs_files"] = ""
            vdims += ["image_gs_files"]
            scatter_df_columns += ["image_gs_file"]
            if file_list is not None:
                image_td = get_target_dict_from_file_list(
                    file_list,
                    derive_image_path,
                    image_bucket=image_bucket,
                    min_version=min_version,
                )
            elif stac_collection is not None:
                image_td = get_target_dict_from_stac(
                    stac_catalog,
                    stac_collection,
                    gs_posixpath_to_auth_url,
                    max_flagged_fraction=max_flagged_fraction,
                    images=True,
                    min_version=min_version,
                )
        if google_drive_id is not None:
            gdf["image_gdrive_files"] = ""
            vdims += ["image_gdrive_files"]
            scatter_df_columns += ["image_gdrive_file"]
            if file_list is not None:
                gdrive_td = get_target_dict_from_file_list(
                    file_list,
                    derive_image_drive_link,
                    service_account_file=service_account_file,
                    google_drive_id=google_drive_id,
                    min_version=min_version,
                )
            elif stac_collection is not None:
                gdrive_td = get_target_dict_from_stac(
                    stac_catalog,
                    stac_collection,
                    derive_image_drive_link,
                    service_account_file=service_account_file,
                    max_flagged_fraction=max_flagged_fraction,
                    min_version=min_version,
                )
        scatter_df = pd.DataFrame(columns=scatter_df_columns)
        # a collection ID has 8 characters
        # characters 4-6 correspond to a specific target
        # id_code_map maps these 3 characters to the corresponding target id
        id_code_map = {}

        for t in td:
            if t not in gdf["id"]:
                continue
            gdf.loc[gdf["id"] == t, "collections"] = "\n".join(
                [td[t][c][p] for c in td[t] for p in td[t][c]]
            )
            gdf.loc[gdf["id"] == t, "ncollections"] = len(list(td[t].keys()))
            if do_html:
                gdf.loc[gdf["id"] == t, "html_files"] = "\n".join(
                    [html_td[t][c][p] for c in td[t] for p in td[t][c]]
                )
            if image_bucket is not None or stac_collection is not None:
                gdf.loc[gdf["id"] == t, "image_gs_files"] = "\n".join(
                    [image_td[t][c][p] for c in td[t] for p in td[t][c]]
                )
            if google_drive_id is not None:
                gdf.loc[gdf["id"] == t, "image_gdrive_files"] = "\n".join(
                    [gdrive_td[t][c][p] or "" for c in td[t] for p in td[t][c]]
                )
            if not public:
                id_code = list(td[t].keys())[0][4:-1]
                gdf.loc[gdf["id"] == t, "target_code"] = id_code
                id_code_map[id_code] = t
            for c in td[t]:
                for p in td[t][c]:
                    columns = [td[t][c][p], t, c, p] + list(
                        gdf.loc[gdf["id"] == t, ["name", "country", "type"]].values[0]
                    )
                    if do_html:
                        columns += [html_td[t][c][p]]
                    if image_bucket is not None or stac_collection is not None:
                        columns += [image_td[t][c][p]]
                    if google_drive_id is not None:
                        columns += [gdrive_td[t][c][p] or ""]
                    scatter_df.loc[len(scatter_df)] = columns
        gdf.loc[gdf["ncollections"] == 0, "default_color"] = "lightgray"
        gdf.loc[gdf["ncollections"] == 0, "fill_color"] = "lightgray"
        gdf.loc[gdf["ncollections"] == 0, "fill_alpha"] = 0.5
        gdf.loc[gdf["ncollections"] == 0, "default_alpha"] = 0.5

        scatter_df["timestamps"] = scatter_df["File"].apply(extract_timestamp)
        scatter_df["timestrings"] = scatter_df["timestamps"].astype(str)
        scatter_df["counts"] = 1
        scatter_df.loc[pd.isna(scatter_df["timestamps"]), "counts"] = 0
        scatter_df = scatter_df.sort_values(by=["timestamps"]).reset_index()
        scatter_df["cumulcounts"] = scatter_df["counts"].cumsum()
        scatter_df["color"] = "#1f77b4"
        scatter_df["size"] = 10
    # end of if file_list is not None

    gdf = gdf.loc[gdf["ncollections"] > 0]

    if nhighlight is not None:
        gdf.loc[gdf["ncollections"] >= nhighlight, "default_color"] = "orange"
        gdf.loc[gdf["ncollections"] >= nhighlight, "fill_color"] = "orange"

    if public:
        base_map = GOOGLE_IMAGERY
    else:
        base_map = gv.tile_sources.EsriImagery()
    bokeh_plot, poly_source, poly_renderer = plot_polygons(
        gdf, vdims, map_tools, base_map, hover_tooltips, title
    )

    inp = NumericInput(value=None, title="Highlight this target id:")

    # callback to highlight the polygon corresponding to the target in the input widget
    inp_callback_code = """
    if (typeof window.zoom_input === "undefined") {
        window.zoom_input = 1;
    }

    var data = poly_source.data;
    var ids = Array.from(data['id']);
    var country = data['country'];
    var selected_id = cb_obj.value;
    var color = data['fill_color'];
    var default_color = data['default_color'];
    var line_color = data['line_color'];
    var xs = data['xs'];
    var ys = data['ys'];
    var name = data['name'];
    var type = data['type'];
    var alpha = Array.from(data['fill_alpha']);
    var default_alpha = Array.from(data['default_alpha']);
    if ('collections' in data) var collections = data['collections'];
    if ('ncollections' in data) var ncollections = Array.from(data['ncollections']);
    if ('target_code' in data) var target_code = data['target_code'];
    if ('html_files' in data) var html_files = data['html_files'];
    if ('image_gs_files' in data) var image_gs_files = data['image_gs_files'];
    if ('image_gdrive_files' in data) var image_gdrive_files = data['image_gdrive_files'];

    var hid = -1;
    for (var i=0;i<ids.length;i++){
        if (ids[i]==selected_id) {
            hid=i;
            break;
        }
    }

    if (hid>=0){
        name.push(name.splice(hid,1)[0]);
        type.push(type.splice(hid,1)[0]);
        xs.push(xs.splice(hid,1)[0]);
        ys.push(ys.splice(hid,1)[0]);
        ids.push(ids.splice(hid,1)[0]);
        country.push(country.splice(hid,1)[0]);
        if ('collections' in data) collections.push(collections.splice(hid,1)[0]);
        if ('target_code' in data) target_code.push(target_code.splice(hid,1)[0]);
        if ('ncollections' in data) {
            ncollections.push(ncollections.splice(hid,1)[0]);
            data['ncollections'] = new Int32Array(ncollections);
        }
        if ('html_files' in data) html_files.push(html_files.splice(hid,1)[0]);
        if ('image_gs_files' in data) image_gs_files.push(image_gs_files.splice(hid,1)[0]);
        if ('image_gdrive_files' in data) image_gdrive_files.push(image_gdrive_files.splice(hid,1)[0]);
        alpha.push(alpha.splice(hid,1)[0]);
        default_alpha.push(default_alpha.splice(hid,1)[0]);
        data['fill_alpha'] = new Float32Array(alpha);
        data['default_alpha'] = new Float32Array(default_alpha);
        data['id'] = new Int32Array(ids);
        default_color.push(default_color.splice(hid,1)[0]);
        line_color.push(line_color.splice(hid,1)[0]);
        for (var i=0;i<color.length;i++){
            color[i] = default_color[i];
            data['fill_alpha'][i] = data['default_alpha'][i];
        }
        color[color.length-1] = 'red';
        data['fill_alpha'][alpha.length-1] = 1;
    } else {
        color[color.length-1] = default_color[default_color.length-1];
        data['fill_alpha'][alpha.length-1] = data['default_alpha'][default_alpha.length-1];
    }
    poly_source.change.emit();

    // if the input widget is entered manually, reset the plot
    if (window.zoom_input==1) {
        //plot.reset.emit();
        var x = poly_source.data["xs"][xs.length-1][0][0];
        var y = poly_source.data["ys"][ys.length-1][0][0];
        const mean = arr => arr.reduce((sum, val) => sum + val, 0) / arr.length;
        const x_offset = 3300000;
        const y_offset = 2400000;
        const mean_x = mean(x);
        const mean_y = mean(y);
        plot.x_range.setv({start: mean_x - x_offset, end:  mean_x + x_offset});
        plot.y_range.setv({start: mean_y - y_offset, end: mean_y + y_offset});
    } else {
        window.zoom_input = 1;
    }
    """

    inp_callback_args = {
        "poly_source": poly_source,
        "plot": bokeh_plot,
    }

    poly_hover = bokeh_plot.select_one(HoverTool)
    poly_hover.callback = CustomJS(
        args={"inp": inp, "poly_source": poly_source},
        code="""
        const selected = cb_data["index"].indices;
        const index = selected[selected.length-1];
        const target_id = poly_source.data["id"][index];

        if (selected.length>0 && inp.value!=target_id) {
            window.zoom_input = 0;
            inp.value = target_id;
        }
        """,
    )

    if file_list is not None or stac_collection is not None:
        if not public:
            target_code_div = Div(text="Target ID:", width=300)
            target_code_inp = TextInput(value="", title="Convert target code to ID", width=150)
            target_code_inp.js_on_change(
                "value",
                CustomJS(
                    args={
                        "id_code_map": id_code_map,
                        "target_code_div": target_code_div,
                    },
                    code="""
                    target_code_div.text = id_code_map[cb_obj.value] !== undefined 
                        ? 'Target ID: ' + id_code_map[cb_obj.value] 
                        : 'No collects with this code';
                    """,
                ),
            )

        taptool = bokeh_plot.select_one(TapTool)
        taptool_callback_args = {"poly_source": poly_source}
        file_type_select_options = ["Data"]
        if do_html:
            file_type_select_options += ["HTML Plots"]
        if image_bucket is not None or stac_collection is not None:
            file_type_select_options += ["Images (gs)"]
        if google_drive_id is not None:
            file_type_select_options += ["Images (gdrive)"]
        selectable_file_type = (
            do_html
            or image_bucket is not None
            or stac_collection is not None
            or google_drive_id is not None
        )
        if selectable_file_type and stac_collection and "Level0" in stac_collection:
            selectable_file_type = False
        if selectable_file_type:
            file_type_select = Select(
                options=file_type_select_options, value="Data", title="File type:"
            )
            taptool_callback_args["file_type_select"] = file_type_select
        # callback to copy the corresponding files when clicking on a polygon
        taptool.callback = CustomJS(
            args=taptool_callback_args,
            code="""
            const selected_indices = poly_source.selected.indices;
            let key;
            if (typeof file_type_select !== 'undefined'){
                if (file_type_select.value==='Data') {
                    key = 'collections';
                } else if (file_type_select.value==='HTML Plots') {
                    key = 'html_files';
                } else if (file_type_select.value==='Images (gs)') {
                    key = 'image_gs_files';
                } else if (file_type_select.value==='Images (gdrive)') {
                    key = 'image_gdrive_files';
                }
            } else {
                key = 'collections';
            }

            // Only create the popup div if it doesn't exist
            if (!document.getElementById("popup-div")) {
                const popup = document.createElement("div");
                popup.id = "popup-div";
                popup.style.position = "fixed";
                popup.style.top = "20%";
                popup.style.left = "40%";
                popup.style.transform = "translate(-50%, -50%)";  // shift by half its size
                popup.style.zIndex = "9999";
                popup.style.background = "white";
                popup.style.border = "1px solid black";
                popup.style.padding = "10px";
                popup.style.maxHeight = "200px";
                popup.style.overflow = "auto";
                popup.style.whiteSpace = "pre-wrap";
                popup.style.display = "none";
                document.body.appendChild(popup);
            }

            if (selected_indices.length > 0) {
                let all_collections = [];
                
                // Loop over all selected polygons
                for (let i = 0; i < selected_indices.length; i++) {
                    const idx = selected_indices[i];
                    const collections = poly_source.data[key][idx];
                    all_collections.push(collections);
                }
                
                const combined_paths = all_collections.join('\\n');

                // Copy to clipboard
                navigator.clipboard.writeText(combined_paths).then(function() {
                    const popup = document.getElementById("popup-div");
                    popup.innerHTML =
                      `<div style='text-align:right; font-weight:bold; cursor:pointer;' onclick='this.parentElement.style.display="none"'>×</div>` +
                      "<b>File paths copied:</b><br>" +
                      combined_paths.split('\\n').map(path => {
                        let name;
                        if (path.includes('core-qaqc')) {
                            const match = path.match(/\\/core\\/(t\\d+)\\/(\\d+)\\/(c[0-9a-f]+)\\/(p\\d+)/i);
                            name = match ? `${match[1]} ${match[2]} ${match[3]} ${match[4]}` : path;
                        } else {
                            name = path.split(/[/\\\\]/).pop();
                        }                        
                        return `<a href='${path}' target='_blank'>${name}</a>`;
                      }).join('<br>');
                    popup.style.display = "block";
                }, function(err) {
                    console.error('Failed to copy text: ', err);
                });
            }
            poly_source.selected.indices = [];
            poly_source.change.emit();
        """,
        )

        scatter_source = ColumnDataSource(scatter_df)
        fig = figure(
            title=f"{scatter_df['counts'].sum()} collects over {len(list(td.keys()))} targets",
            width=350,
            height=300,
            x_axis_type="datetime",
            tools="pan,wheel_zoom,box_zoom,reset,tap",
            active_drag="pan",
            active_scroll="wheel_zoom",
        )
        scatter = fig.scatter(
            "timestamps",
            "cumulcounts",
            source=scatter_source,
            color="color",
            size="size",
        )
        scatter_hover = HoverTool(
            tooltips=[
                ("Target ID", "@tid"),
                ("Collection ID", "@cid"),
                ("Process ID", "@pid"),
                ("Country", "@country"),
                ("Name", "@name"),
                ("Type", "@type"),
                ("UTC Time", "@timestrings"),
            ],
            renderers=[scatter],
        )
        fig.add_tools(scatter_hover)

        scatter_taptool = fig.select_one(TapTool)
        scatter_taptool_callback_args = {"scatter_source": scatter_source}
        if do_html or image_bucket is not None:
            scatter_taptool_callback_args["file_type_select"] = file_type_select

        # callback to copy the corresponding file path when clicking on the scatter points
        scatter_taptool.callback = CustomJS(
            args=scatter_taptool_callback_args,
            code="""
            const selected = scatter_source.selected.indices;
            let key;
            if (typeof file_type_select !== 'undefined'){
                if (file_type_select.value==='Data') {
                    key = 'File';
                } else if (file_type_select.value==='HTML Plots') {
                    key = 'html_file';
                } else if (file_type_select.value==='Images (gs)') {
                    key = 'image_gs_file';
                } else if (file_type_select.value==='Images (gdrive)') {
                    key = 'image_gdrive_file';
                }
            } else {
                key = 'File';
            }
            const file_path = scatter_source.data[key][selected[selected.length-1]];

            navigator.clipboard.writeText(file_path);

            console.log(file_path);
            if (key==='image_gdrive_file' || file_path.endsWith(".png") || file_path.endsWith(".html")) {
                window.open(file_path,'_blank');
            }

            scatter_source.selected.indices = [];
            scatter_source.change.emit()

            """,
        )

        # CustomJS Callback to Highlight Polygons and scatter points on scatter Hover
        # this does it by changing the value of the input widget, which triggers the input callback
        # that will also highlight the corresponding scatter points
        scatter_hover.callback = CustomJS(
            args={"scatter_source": scatter_source, "inp": inp},
            code="""
            var hovered_indices = cb_data["index"].indices;
            const scatter_data = scatter_source.data;
            const hovered_index = hovered_indices[hovered_indices.length-1];
            const target_id = scatter_source.data["tid"][hovered_index];

            if (hovered_indices.length>0 && inp.value!=target_id){
                inp.value = target_id;
            } 

            setTimeout(function() {
                // this is to only keep the last tooltip when hovering over clumped points
                // set the other tooltips display to none
                var tooltips = window.document.querySelectorAll(".bk-Tooltip")[0]?.shadowRoot?.children[9]?.children[0]?.children;
                
                if (tooltips) {
                    for (let i = 0; i < tooltips.length - 1; i++) {
                        tooltips[i].style.display = 'none';
                    }
                } else {
                    console.warn("Tooltips not found");
                }
            }, 100);
            """,
        )

        inp_callback_args["scatter_source"] = scatter_source
        # callback to highlight scatter points corresponding to the target in the input widget
        inp_callback_code += """
        var scatter_colors = scatter_source.data["color"];
        var scatter_size = scatter_source.data["size"];
        var ids = scatter_source.data["tid"];

        for (let i = 0; i < ids.length; i++) {
            scatter_colors[i] = (ids[i] === selected_id) ? "red" : "#1f77b4";
            scatter_size[i] = (ids[i] === selected_id) ? 20 : 10;
        }

        scatter_source.change.emit();        
        """

        start = scatter_df["timestamps"][0].date()
        end = scatter_df["timestamps"][len(scatter_df.index) - 1].date()
        date_slider = DateRangeSlider(
            value=(start, end),
            start=start,
            end=end,
            width=300,
        )
        date_slider_info_div = Div(
            text=f"{scatter_df['counts'].sum()} collects in selected date range",
            width=400,
        )
        # callback to update a text Div with the number of collects in the selected date range
        date_slider_callback = CustomJS(
            args={"info_div": date_slider_info_div, "scatter_source": scatter_source},
            code="""
            const timestamps = scatter_source.data["timestamps"];
            const start = cb_obj.value[0];
            const end = cb_obj.value[1] + 86400000; // make the last date inclusive
            const count = timestamps.filter(x => x >= start && x <= end).length;
            info_div.text = `${count} collects in selected date range`;
            """,
        )
        date_slider.js_on_change("value_throttled", date_slider_callback)
        date_slider_button = Button(label="Copy collection paths in selected date range", width=300)
        # callback to copy the files in the selected date range
        date_slider_button_callback_args = {
            "scatter_source": scatter_source,
            "date_slider": date_slider,
        }
        if selectable_file_type:
            date_slider_button_callback_args["file_type_select"] = file_type_select
        date_slider_button.js_on_click(
            CustomJS(
                args=date_slider_button_callback_args,
                code="""
            const timestamps = scatter_source.data["timestamps"];
            const ids = scatter_source.data["tid"];
            let key;
            if (typeof file_type_select !== 'undefined'){
                if (file_type_select.value==='Data') {
                    key = 'File';
                } else if (file_type_select.value==='HTML Plots') {
                    key = 'html_file';
                } else if (file_type_select.value==='Images (gs)') {
                    key = 'image_gs_file';
                } else if (file_type_select.value==='Images (gdrive)') {
                    key = 'image_gdrive_file';
                }
            } else {
                key = 'File';
            }

            const paths = scatter_source.data[key];
            const start = date_slider.value[0];
            const end = date_slider.value[1] + 86400000; // make the last date inclusive
            let selected_paths = [];
            let selected_ids = [];
            for (let i=0;i<timestamps.length;i++){
                if (timestamps[i] >= start && timestamps[i]<= end){
                    selected_paths.push(paths[i]);
                    selected_ids.push(ids[i]);
                }
            }

            // sort the selected paths by target id
            const sortedIndices = selected_ids.map((value, index) => index)
                        .sort((i, j) => selected_ids[i] - selected_ids[j]);
            const sorted_paths = sortedIndices.map(i => selected_paths[i]);

            const combined_paths = sorted_paths.join('\\n');
            
            // Copy to clipboard
            navigator.clipboard.writeText(combined_paths).then(function() {
                alert(sorted_paths.length+` File paths copied to clipboard`);
            }, function(err) {
                console.error('Failed to copy text: ', err);
            });
            """,
            )
        )

        box_select = bokeh_plot.select_one(BoxSelectTool)
        box_select_callback_args = {
            "box_select": box_select,
            "taptool": taptool,
            "scatter_source": scatter_source,
            "poly_source": poly_source,
        }
        if selectable_file_type:
            box_select_callback_args["file_type_select"] = file_type_select
        bokeh_plot.js_on_event(
            "selectiongeometry",
            CustomJS(
                args=box_select_callback_args,
                code="""
            if (poly_source.selected.indices.length>0){
                const selected = poly_source.selected.indices;
                const poly_ids = poly_source.data["id"];
                const targets_in_box = selected.map(i => poly_ids[i]);
                let key;
                if (typeof file_type_select !== 'undefined'){
                    if (file_type_select.value==='Data') {
                        key = 'File';
                    } else if (file_type_select.value==='HTML Plots') {
                        key = 'html_file';
                    } else if (file_type_select.value==='Images (gs)') {
                        key = 'image_gs_file';
                    } else if (file_type_select.value==='Images (gdrive)') {
                        key = 'image_gdrive_file';
                    }
                } else {
                    key = 'File';
                }
                const paths = scatter_source.data[key];
                const scatter_ids = scatter_source.data["tid"];

                let selected_paths = [];
                let selected_ids = [];
                for (let i=0;i<paths.length;i++){
                    if (targets_in_box.includes(scatter_ids[i])){
                        selected_paths.push(paths[i]);
                        selected_ids.push(scatter_ids[i]);
                    }
                }

                // sort the selected paths by target id
                const sortedIndices = selected_ids.map((value, index) => index)
                            .sort((i, j) => selected_ids[i] - selected_ids[j]);
                const sorted_paths = sortedIndices.map(i => selected_paths[i]);

                const combined_paths = sorted_paths.join('\\n');
                
                // Copy to clipboard
                navigator.clipboard.writeText(combined_paths).then(function() {
                    alert(sorted_paths.length+` File paths copied to clipboard for `+targets_in_box.length+` targets`);
                }, function(err) {
                    console.error('Failed to copy text: ', err);
                });
                poly_source.selected.indices = [];
                poly_source.change.emit();
            }
        """,
            ),
        )
    # enf of if file_list is not None

    inp_callback = CustomJS(args=inp_callback_args, code=inp_callback_code)
    inp.js_on_change("value", inp_callback)

    if nhighlight is not None:
        highlight_legend = f"""
      <div style="display:flex; align-items:center; margin-top:5px;">
        <div style="width:15px; height:15px; background-color:orange; margin-right:5px;"></div>
        <span> >= {nhighlight} collections </span>
      </div>
        """
    else:
        highlight_legend = ""

    legend_div = Div(
        text=f"""
    <div style="padding:10px; width:150px;">

      <div style="display:flex; align-items:center; margin-top:5px;">
        <div style="width:15px; height:15px; background-color:purple; margin-right:5px;"></div>
        <span>Oil & Gas</span>
      </div>
      <div style="display:flex; align-items:center; margin-top:5px;">
        <div style="width:15px; height:15px; background-color:green; margin-right:5px;"></div>
        <span>Agriculture</span>
      </div>
      <div style="display:flex; align-items:center; margin-top:5px;">
        <div style="width:15px; height:15px; background-color:deepskyblue; margin-right:5px;"></div>
        <span>Cal/Val</span>
      </div>
      {highlight_legend}
    </div>
    """
    )

    alpha_button = Button(label="Zero Polygon Alpha", button_type="warning")
    # callback to change the alpha of the polygons
    alpha_button_callback = CustomJS(
        args={
            "poly_source": poly_source,
            "alpha_button": alpha_button,
            "poly_renderer": poly_renderer,
        },
        code="""
        var data = poly_source.data;

        if (alpha_button.button_type==="warning") {
            alpha_button.button_type = "primary";
            alpha_button.label = "Raise Polygon Alpha";
            data['fill_alpha'] = Array(data["fill_alpha"].length).fill(0);
        } else {
            alpha_button.button_type = "warning";
            alpha_button.label = "Zero Polygon Alpha";
            data['fill_alpha'] = data['default_alpha'].slice();
        }
        poly_renderer.glyph.fill_alpha = {field: 'fill_alpha'};

        poly_source.change.emit();
    """,
    )
    alpha_button.js_on_click(alpha_button_callback)

    creation_time_div = Div(
        text=f"<font size=2 color='teal'><b>Last update</b></font>: {pd.Timestamp.strftime(pd.Timestamp.utcnow(),'%Y-%m-%d %H:%M UTC')}",
        width=300,
    )

    country_div = Div(text="Target IDs in selected country:", width=300)
    country_input = Select(
        value=None,
        options=sorted(list(set(gdf["country"]))),
        width=200,
        title="Get Target IDs in:",
    )
    country_input_callback_code = """
        const countries = poly_source.data["country"];
        const ids = poly_source.data["id"];
        const ids_in_country = ids.filter((_, i) => countries[i] === cb_obj.value);
        // Break ids_in_country into chunks of 10
        function chunkArray(array, chunkSize) {
            const chunks = [];
            for (let i = 0; i < array.length; i += chunkSize) {
                chunks.push(array.slice(i, i + chunkSize));
            }
            return chunks;
        }

        // Convert each chunk to a string and join with line breaks
        const formattedText = chunkArray(ids_in_country, 10)
            .map(chunk => chunk.join(", "))
            .join("<br>");
        country_div.text = ids_in_country.length + " target IDs in selected country:<br>"+formattedText;
        """

    if file_list is not None or stac_collection is not None:
        country_input_callback_code += """
            const countries_scatter = scatter_source.data["country"];
            const ncollects = countries_scatter.filter(item => item === cb_obj.value).length;
            country_div.text = country_div.text + "<br>Total number of collections: "+ncollects;
            """
        country_button_callback_args = {
            "country_input": country_input,
            "scatter_source": scatter_source,
        }
        if selectable_file_type:
            country_button_callback_args["file_type_select"] = file_type_select
        country_button = Button(label="Copy collection paths in selected country", width=300)
        country_button.js_on_click(
            CustomJS(
                args=country_button_callback_args,
                code="""
                var countries = scatter_source.data["country"];
                var scatter_ids = scatter_source.data["tid"];
                let key;
                if (typeof file_type_select !== 'undefined'){
                    if (file_type_select.value==='Data') {
                        key = 'File';
                    } else if (file_type_select.value==='HTML Plots') {
                        key = 'html_file';
                    } else if (file_type_select.value==='Images (gs)') {
                        key = 'image_gs_file';
                    } else if (file_type_select.value==='Images (gdrive)') {
                        key = 'image_gdrive_file';
                    }
                } else {
                    key = 'File';
                }
                const paths = scatter_source.data[key]; 

                let selected_paths = [];
                let selected_ids = [];
                for (let i=0;i<paths.length;i++){
                    if (countries[i] === country_input.value){
                        selected_paths.push(paths[i]);
                        selected_ids.push(scatter_ids[i]);
                    }
                }

                // sort the selected paths by target id
                const sortedIndices = selected_ids.map((value, index) => index)
                            .sort((i, j) => selected_ids[i] - selected_ids[j]);
                const sorted_paths = sortedIndices.map(i => selected_paths[i]);

                const combined_paths = sorted_paths.join('\\n');
                
                // Copy to clipboard
                navigator.clipboard.writeText(combined_paths).then(function() {
                    alert(sorted_paths.length+` File paths copied to clipboard`);
                }, function(err) {
                    console.error('Failed to copy text: ', err);
                });
                """,
            )
        )
    country_input.js_on_change(
        "value",
        CustomJS(
            args={
                "country_div": country_div,
                "poly_source": poly_source,
                "scatter_source": scatter_source,
            },
            code=country_input_callback_code,
        ),
    )

    if file_list is not None or stac_collection is not None:
        if public:
            note_div = Div(
                width=1000,
                text="""
            MethaneSAT observes over a set of targets indicated by polygons on the map. We call each MethaneSAT "snapshot" a collection.<br><br>
            Hover on target polygons to see more information on a given target.<br><br>
            The scatter plot shows the time series of individual collections.<br><br>
            When hovering on a target on the map, it is highlighted in red on the map, and all collections over that target are highlighted in red in the scatter plot.<br><br>
            Clicking on a target on the map will copy the image paths to all the collections in that target.<br><br>
            Clicking on a collection on the scatter plot will pop-up the Level 3 image for that collection.<br><br>
            <font color='deepskyblue'><b>Cal/Val</b></font> targets are used for Calibration or Validation and consist of background targets and/or targets that cover ground-based instruments from <a href='https://tccondata.org/'>TCCON</a> or <a href='https://www.imk-asf.kit.edu/english/COCCON.php'>COCCON</a> that also measure methane.<br><br>
            The images show the total column dry-air mole fraction of methane (XCH<sub>4</sub>) as well as surface albedo at 1628 nm.<br><br>
            The XCH<sub>4</sub> colorbar range in the images is set to median(XCH<sub>4</sub>)&plusmn2*standard_deviation(XCH<sub>4</sub>), with the standard deviation capped at 65 ppb.<br><br>
            Holes in the images result from data flagged in our quality analysis step, most frequent flags are over low signal footprints (water, shadows), and over clouds.<br><br>

            <font size='2' color='teal'><b>Other ways to select images:</b></font><br><br>
            Note the toolbar options on the top right of each plot.<br>
            The Box_Select tool in the map can be used to copy to clipboard the image paths to all the collections of the selected targets.<br><br>
            There is a date range slider and a button below the scatter plot to select image paths in a given date range.<br><br>
            Use the dropdown to list target IDs in a specific country, and the button below to copy all the image paths of collections in that country.<br><br>

            <font size='2' color='orange'><b>Disclaimer:</b></font><br><br>

            The L3 images available here are an early preview, the underlying data is subject to change before the official MethaneSAT public L3 data release.<br><br>

            The data has undergone automated quality checks and expert review but the images may still contain artifacts. For example concentration at the edges of clouds may appear anomalous, and some striping may be apparent in the flight direction.<br><br>

            <font size='2' color='teal'><b>Data access:</b></font><br><br>

            The images presented here don't all have publicly available data yet.

            To discover available data visit <a href="https://www.methanesat.org/data">https://www.methanesat.org/data</a> to find links to the MethaneSAT web portal and Google Earth Engine.<br><br>

            <font size='2' color='teal'><b>Contact:</b></font><br><br>
            <a href="https://www.methanesat.org/contact">https://www.methanesat.org/contact</a>
            """,
            )
            map = Row(
                bokeh_plot,
                Column(
                    inp,
                    legend_div,
                    fig,
                    date_slider,
                    date_slider_info_div,
                    date_slider_button,
                    country_input,
                    country_div,
                    country_button,
                    creation_time_div,
                ),
            )
            map.sizing_mode = "stretch_both"
            main_tab = TabPanel(child=map, title="Map")
            notes_tab = TabPanel(child=note_div, title="Information")
            layout = Tabs(tabs=[main_tab, notes_tab])
        elif selectable_file_type:
            layout = Row(
                bokeh_plot,
                Column(
                    inp,
                    Row(legend_div, Column(target_code_inp, target_code_div)),
                    fig,
                    date_slider,
                    date_slider_info_div,
                    date_slider_button,
                    file_type_select,
                    alpha_button,
                    country_input,
                    country_div,
                    country_button,
                    creation_time_div,
                ),
            )
        else:
            layout = Row(
                bokeh_plot,
                Column(
                    inp,
                    Row(legend_div, Column(target_code_inp, target_code_div)),
                    fig,
                    date_slider,
                    date_slider_info_div,
                    date_slider_button,
                    alpha_button,
                    country_input,
                    country_div,
                    country_button,
                    creation_time_div,
                ),
            )
    else:
        layout = Row(
            bokeh_plot,
            Column(
                inp,
                legend_div,
                alpha_button,
                country_input,
                country_div,
                creation_time_div,
            ),
        )

    layout.sizing_mode = "stretch_both"

    if write:
        with open(outfile, "w") as out:
            out.write(file_html(layout, CDN, "MethaneSAT targets", suppress_callback_warning=True))

    return layout, bokeh_plot


def make_msat_targets_map_tabs(
    infile: str,
    outfile: str,
    title: str = "MethaneSAT targets",
    tab_title: Optional[list[str]] = None,
    stac_catalog: Optional[Client] = None,
    stac_collection_list: Optional[list[Optional[str]]] = None,
    max_flagged_fraction_list: Optional[list[float]] = None,
    file_list: Optional[list[Optional[str]]] = None,
    image_bucket: Optional[list[Optional[str]]] = None,
    html_bucket: Optional[list[Optional[str]]] = None,
    google_drive_id: Optional[list[Optional[str]]] = None,
    service_account_file: Optional[str] = None,
    nhighlight: Optional[list[Optional[int]]] = None,
    public: bool = False,
    public_bucket: Optional[list[Optional[str]]] = None,
    min_version: Optional[list[Optional[str]]] = None,
):
    """
    Read the list of targets from the infile geojson file

    Inputs:
        infile (str): input geojson file with all the target polygons
        outfile (str): full path to the output html file
        title (str): map title
        tab_title (Optional[list[str]]): name of the tabs in the final layout
        file_list (Optional[str]): full path to list of data bucket files
        service_account_file (str): full path to the Google Drive API service account file
        google_drive_id (str): Google Drive folder ID, must have been shared with the service account
        service_account_file (str): full path to the service account file
        public (bool): if True, only link bucket images and only show targets with at least 1 collect
    """

    layouts, maps = zip(
        *[
            make_msat_targets_map(
                infile,
                outfile,
                title,
                stac_catalog,
                stac_collection_list[i],
                max_flagged_fraction_list[i],
                file_list[i],
                image_bucket[i],
                html_bucket[i],
                google_drive_id[i],
                service_account_file,
                nhighlight[i],
                public,
                public_bucket[i],
                min_version[i],
                write=False,
            )
            for i, v in enumerate(tab_title)
        ]
    )

    if len(maps) > 1:
        for m in maps[1:]:
            m.x_range = maps[0].x_range
            m.y_range = maps[0].y_range

    tabs = [TabPanel(child=layouts[i], title=v) for i, v in enumerate(tab_title)]

    layout = Tabs(
        tabs=tabs,
        stylesheets=[
            InlineStyleSheet(
                css="""
                    div.bk-tab {
                        background-color: lightcyan;
                        font-weight: bold;
                        border-color: darkgray;
                        color: teal;
                    }
                    div.bk-tab.bk-active {
                        background-color: lightblue;
                        border-color: teal;
                        color: teal;
                        font-weight: bold;
                    }
                    div.bk-header {
                        border-bottom: 0px !important;
                    }
                    """
            )
        ],
    )

    layout.sizing_mode = "stretch_both"

    with open(outfile, "w") as out:
        out.write(file_html(layout, CDN, "MethaneSAT targets", suppress_callback_warning=True))


def none_or_str(value: str):
    return None if value == "None" else value


def none_or_int(value: str):
    return None if value == "None" else int(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("infile", help="full path to the input geojson file")
    parser.add_argument("outfile", help="full path to the output html file")
    parser.add_argument("-t", "--title", default="MethaneSAT targets", help="Map title")
    parser.add_argument("--stac-address", default=None, help="STAC catalog address")
    parser.add_argument(
        "--stac-collection",
        default=[None],
        nargs="+",
        type=none_or_str,
        help="STAC collection name (e.g. MethaneSAT_Level2_post)",
    )
    parser.add_argument(
        "--max-flagged-fraction",
        default=[1],
        nargs="+",
        type=float,
        help="When using STAC, only keep collects with less than this flagged fraction",
    )
    parser.add_argument(
        "-f",
        "--file-list",
        nargs="+",
        default=[None],
        type=none_or_str,
        help="full path to a list of bucket path, the collections file paths will be added to the targets hover tooltips",
    )
    parser.add_argument(
        "--tab-title",
        nargs="+",
        help="when generating multi-level maps under tabs, sets the tab titles",
    )
    parser.add_argument(
        "-i",
        "--image-bucket",
        default=[None],
        nargs="+",
        type=none_or_str,
        help="full path to the bucket where the collect pngs are stored",
    )
    parser.add_argument(
        "--html-bucket",
        default=[None],
        nargs="+",
        type=none_or_str,
        help="full path to the bucket where the collect html are stored",
    )
    parser.add_argument(
        "-g",
        "--google-drive-id",
        default=[None],
        nargs="+",
        type=none_or_str,
        help="Google drive folder ID for uploading",
    )
    parser.add_argument(
        "-s",
        "--service-account-file",
        default=None,
        help="full path to the google service account file, only used if --google-drive is given",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="if given, generate a public map that only shows targets with at least 1 collect and only links to images",
    )
    parser.add_argument(
        "--public-bucket",
        default=[None],
        type=none_or_str,
        nargs="+",
        help="Use to change the path of the image links to a different bucket",
    )
    parser.add_argument(
        "--nhighlight",
        default=[None],
        type=none_or_int,
        nargs="+",
        help="Targets with >=nhighlight collections will be highlighted in orange",
    )
    parser.add_argument(
        "--min-version",
        default=[None],
        type=none_or_str,
        nargs="+",
        help="For each level, the minimum version number to include",
    )
    args = parser.parse_args()

    print(datetime.strftime(datetime.utcnow(), "%Y-%m-%d UPDATE MSAT MAP"))

    stac_catalog = Client.open(args.stac_address) if args.stac_address else None

    if len(args.file_list) == 1:
        _ = make_msat_targets_map(
            args.infile,
            args.outfile,
            args.title[0],
            stac_catalog,
            args.stac_collection[0],
            args.max_flagged_fraction[0],
            args.file_list[0],
            args.image_bucket[0],
            args.html_bucket[0],
            args.google_drive_id[0],
            args.service_account_file,
            args.nhighlight[0],
            args.public,
            args.public_bucket[0],
            args.min_version[0],
        )
    else:
        if (
            len(
                set(
                    [
                        len(i)
                        for i in [
                            args.tab_title,
                            args.stac_collection,
                            args.max_flagged_fraction,
                            args.file_list,
                            args.public_bucket,
                            args.image_bucket,
                            args.html_bucket,
                            args.google_drive_id,
                        ]
                    ]
                )
            )
            != 1
        ):
            raise Exception("List arguments are not all the same length")
        make_msat_targets_map_tabs(
            args.infile,
            args.outfile,
            args.title,
            args.tab_title,
            stac_catalog,
            args.stac_collection,
            args.max_flagged_fraction,
            args.file_list,
            args.image_bucket,
            args.html_bucket,
            args.google_drive_id,
            args.service_account_file,
            args.nhighlight,
            args.public,
            args.public_bucket,
            args.min_version,
        )


if __name__ == "__main__":
    main()
