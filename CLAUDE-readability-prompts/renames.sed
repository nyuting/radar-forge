# Renames A and B of the readability pass, for a Markdown page (also safe on .py and .toml).
#   Radar.unambiguous_bistatic_range_m        -> Radar.range_period_m
#   Radar.unambiguous_bistatic_range_rate_mps -> Radar.rate_period_mps
#   Radar.unambiguous_delay_s                 -> Radar.delay_period_s
#   FixedDiscretes.report_probability         -> detection_probability (and its TOML key)
# The geometry stage's printed keys are the same strings, so the same rules rename them.
# Usage (GNU or BSD sed): sed -E -i.bak -f renames.sed page.md   (BSD: sed -E -i '' -f ...)
# Word bounds are spelt [^[:alnum:]_] so that BSD and GNU sed agree; each rule runs twice
# because a bound character consumed by one match cannot start the next (`a`, `a`).
# RangeDopplerProduct.unambiguous_range_m is not renamed here.

# The glossary lead-in's exception goes with B: on one line, or split over two.
s/, `report_probability`[[:space:]]+excepted\././
/, `report_probability`$/{
$!N
s/, `report_probability`(\n)excepted\. /.\1/
}

# The names, word-bounded.
s/(^|[^[:alnum:]_])unambiguous_bistatic_range_rate_mps([^[:alnum:]_]|$)/\1rate_period_mps\2/g
s/(^|[^[:alnum:]_])unambiguous_bistatic_range_rate_mps([^[:alnum:]_]|$)/\1rate_period_mps\2/g
s/(^|[^[:alnum:]_])unambiguous_bistatic_range_m([^[:alnum:]_]|$)/\1range_period_m\2/g
s/(^|[^[:alnum:]_])unambiguous_bistatic_range_m([^[:alnum:]_]|$)/\1range_period_m\2/g
s/(^|[^[:alnum:]_])unambiguous_delay_s([^[:alnum:]_]|$)/\1delay_period_s\2/g
s/(^|[^[:alnum:]_])unambiguous_delay_s([^[:alnum:]_]|$)/\1delay_period_s\2/g
s/(^|[^[:alnum:]_])report_probability([^[:alnum:]_]|$)/\1detection_probability\2/g
s/(^|[^[:alnum:]_])report_probability([^[:alnum:]_]|$)/\1detection_probability\2/g

# Where a page gave both names, one is left (the glossary's Notation rows).
s/`range_period_m`, `range_period_m`/`range_period_m`/g
s/`rate_period_mps`, `rate_period_mps`/`rate_period_mps`/g

# Glosses that explained the old name and now repeat the new one (page 1).
s/`range_period_m` \(the range period\)/`range_period_m`/g
s/`rate_period_mps` \(the rate period\)/`rate_period_mps`/g
s/^\| Unambiguous delay \|/| Delay period |/
