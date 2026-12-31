"""Convert the sRGB display image to a tagged print raster and proof it."""
import json

from PIL import Image, ImageCms, ImageDraw, ImageOps, ImageChops, ImageStat
from step_cache import sha


def deliver(spec, source, dest, icc):
    dpi = spec["dpi"]
    bleed = spec.get("bleed_mm", 0)
    safe = spec.get("safe_mm", 0)
    outer = [v + 2*bleed for v in spec["trim_mm"]]
    w, h = (round(v*dpi/25.4) for v in outer)
    def rect(mm):
        n = round(mm*dpi/25.4)
        return [n, n, w-n, h-n]

    trim, live = rect(bleed), rect(bleed+safe)
    if min(live[2]-live[0], live[3]-live[1]) < 1:
        raise ValueError("Empty safe area at requested dpi")
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
    target = ImageCms.getOpenProfile(str(icc)) if icc else srgb
    mode = target.profile.xcolor_space.strip()
    if mode not in ("RGB", "CMYK"):
        raise ValueError("Supply RGB or CMYK profile")
    intent = spec.get("intent", "relative")
    code = ("perceptual", "relative", "saturation", "absolute").index(intent)
    with Image.open(source) as im:
        ppi = min(im.width/w, im.height/h) * dpi
        image = ImageOps.fit(im.convert("RGBA"), (w, h), method=Image.Resampling.LANCZOS)
    if "matte" not in spec and image.getchannel("A").getextrema()[0] < 255:
        raise ValueError("Print transparency requires an explicit matte")
    base = Image.new("RGBA", (w, h), spec.get("matte", "#ffffff"))
    base.alpha_composite(image)
    before = base.convert("RGB")
    converted = ImageCms.profileToProfile(before, srgb, target, renderingIntent=code, outputMode=mode)
    path = dest / "print.tif"
    tag = target.tobytes() if not icc else icc.read_bytes()
    converted.save(path, dpi=(dpi, dpi), icc_profile=tag, compression="tiff_lzw")
    with Image.open(path) as out:
        if (out.mode != mode or out.size != (w, h) or out.info.get("icc_profile") != tag
                or any(abs(v-dpi) > .01 for v in out.info["dpi"]) or
                ImageChops.difference(out, converted).getbbox(alpha_only=False)):
            raise ValueError("Print TIFF round trip mismatch")
        proof = ImageCms.profileToProfile(out, target, srgb, outputMode="RGB", renderingIntent=1)
        channels = dict(zip(out.getbands(), out.getextrema()))
    proof.save(dest / "proof.png", icc_profile=srgb.tobytes())
    shift = ImageChops.difference(before, proof)
    report = dict(**spec, pixels=[w, h], outer_mm=[v*25.4/dpi for v in (w,h)], source_ppi=ppi,
                  mode=mode, profile=ImageCms.getProfileName(target).strip(), icc_sha256=sha(icc) if icc else None,
                  trim_xyxy=trim, safe_xyxy=live, channel_ranges=channels,
                  soft_proof_mae_rgb=ImageStat.Stat(shift).mean,
                  soft_proof_max_rgb=[v for _, v in shift.getextrema()])
    report["intent"] = intent
    draw = ImageDraw.Draw(proof)
    for (l,t,r,b), color in ((trim, "#ff4040"), (live, "#00ffff")):
        draw.rectangle((l,t,r-1,b-1), outline=color, width=max(1, dpi//150))
    proof.save(dest / "guides.png")
    (dest / "print.json").write_text(json.dumps(report, indent=2))
