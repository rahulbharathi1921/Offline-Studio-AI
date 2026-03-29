STYLE_PROMPTS = {
    "cinematic_portrait": {
        "label": "Cinematic Portrait",
        "prompt": (
            "cinematic portrait, professional lighting, natural skin tones, realistic facial features, "
            "editorial photo finish, balanced contrast, sharp focus on eyes"
        ),
        "boost_levels": [
            "soft key light, rich shadows, detailed facial features",
            "crisp facial detail, elegant color grade, natural skin texture",
            "premium studio portrait, professional retouching",
        ],
        "negative_prompt": (
            "blurry, distorted face, bad anatomy, extra limbs, cartoon face, anime face, text, watermark, "
            "malformed face, asymmetrical eyes, unnatural skin"
        ),
        "detail_boost_multiplier": 1.1,
        "recommended_model_bias": "general",
    },
    "storybook": {
        "label": "Storybook Illustration",
        "prompt": (
            "storybook illustration, gentle lighting, charming composition, clean shapes, "
            "soft artistic rendering, illustrated cover look, natural facial proportions"
        ),
        "boost_levels": [
            "delicate brushwork, warm palette, expressive facial features",
            "graceful illustrated scene, polished finish, clear facial details",
            "refined visual storytelling, professional illustration quality",
        ],
        "negative_prompt": (
            "blurry, distorted face, bad anatomy, noisy texture, thick paint strokes, anime face, text, watermark, "
            "malformed features, unnatural proportions"
        ),
        "detail_boost_multiplier": 1.0,
        "recommended_model_bias": "general",
    },
    "poster_art": {
        "label": "Poster Art",
        "prompt": (
            "dramatic poster art, bold composition, striking light, vivid controlled colors, "
            "graphic impact, promotional artwork, clear facial features"
        ),
        "boost_levels": [
            "strong silhouette, premium composition, defined facial structure",
            "dramatic color grade, clean edges, professional retouching",
            "hero image framing, cinematic quality, sharp details",
        ],
        "negative_prompt": (
            "blurry, muddy, low contrast, distorted face, messy composition, extra limbs, text, watermark, "
            "unnatural facial structure, poor lighting"
        ),
        "detail_boost_multiplier": 1.15,
        "recommended_model_bias": "general",
    },
    "soft_illustration": {
        "label": "Soft Illustration",
        "prompt": (
            "soft illustration, clean shapes, smooth tones, gentle atmosphere, tasteful stylization, "
            "polished illustrative finish, natural facial proportions"
        ),
        "boost_levels": [
            "graceful color transitions, clean design, soft facial features",
            "delicate stylization, elegant mood, refined illustration",
            "soft-focus illustration, professional artistic quality",
        ],
        "negative_prompt": (
            "blurry, low quality, distorted face, bad anatomy, harsh artifacts, cartoon exaggeration, text, watermark, "
            "unnatural facial features, poor proportions"
        ),
        "detail_boost_multiplier": 1.05,
        "recommended_model_bias": "general",
    },
}
