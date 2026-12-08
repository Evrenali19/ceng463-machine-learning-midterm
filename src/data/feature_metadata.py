"""Curated mapping between ARFF attribute names and DOCX feature sections.

IMPORTANT — provenance of each field:

* ``docx_order`` / ``heading_keyword``: the DOCX never uses the ARFF attribute
  names. The mapping below is an *inference* from (a) identical ordering of the
  30 DOCX sections and the 30 ARFF feature attributes and (b) semantic match of
  names. ``tests/test_docx_extraction.py`` checks that every ``heading_keyword``
  occurs in the DOCX heading at ``docx_order``.
* ``meaning``: short paraphrase of the DOCX prose (not new information).
* ``doc_notes``: documentation issues found by reading the full extraction
  (``docs/source_extracts/docx_full_extraction.md``). Each note quotes or
  points to DOCX text. They describe *documentation* problems, not results.

The rule text itself is NOT stored here; it is read from the DOCX at runtime.
"""

from __future__ import annotations

FEATURES: list[dict] = [
    dict(arff_name="having_IP_Address", docx_order=1, heading_keyword="IP Address",
         meaning="Whether an IP address (possibly hex-encoded) is used instead of a domain name in the URL.",
         doc_notes=[]),
    dict(arff_name="URL_Length", docx_order=2, heading_keyword="Long URL",
         meaning="Length of the full URL in characters, discretised by thresholds 54 and 75.",
         doc_notes=[
             "Prose says 'if the length of the URL is greater than or equal 54 characters then the URL classified as phishing' (2 outcomes) but the rule has 3 outcomes (<54 / 54-75 / otherwise).",
             "Prose: '1220 URLs lengths equals to 54 or more which constitute 48.8% of the total dataset size' -> implies a total of about 2,500 URLs, not the 11,055 rows of the ARFF; the DOCX statistics may refer to a different/earlier dataset.",
         ]),
    dict(arff_name="Shortining_Service", docx_order=3, heading_keyword="Shortening",
         meaning="Whether a URL shortening service (e.g. TinyURL, bit.ly) is used.",
         doc_notes=["ARFF name is misspelled ('Shortining'). Rule condition is just 'TinyURL'; the list of shortening services checked is not given."]),
    dict(arff_name="having_At_Symbol", docx_order=4, heading_keyword="@",
         meaning="Whether the URL contains an '@' symbol.",
         doc_notes=[]),
    dict(arff_name="double_slash_redirecting", docx_order=5, heading_keyword="//",
         meaning="Position of the last occurrence of '//' in the URL (redirection inside the path).",
         doc_notes=["Prose: '//' expected at the 6th position for HTTP and 7th for HTTPS; rule uses a single threshold '> 7'. Index base (0/1) not stated."]),
    dict(arff_name="Prefix_Suffix", docx_order=6, heading_keyword="Prefix or Suffix",
         meaning="Whether the domain name contains a dash '-' (prefix/suffix separated by '-').",
         doc_notes=["Prose: 'The dash symbol is rarely used in legitimate URLs'. Compare with the observed code shares in the audit (see dataset_audit.md)."]),
    dict(arff_name="having_Sub_Domain", docx_order=7, heading_keyword="Sub Domain",
         meaning="Number of dots in the domain part after removing 'www.' and the ccTLD (sub-domain count).",
         doc_notes=["Prose: dots > 1 -> Suspicious, dots > 2 -> Phishing, no sub-domain -> Legitimate. Rule: dots = 1 -> Legitimate, = 2 -> Suspicious, otherwise -> Phishing ('otherwise' formally also covers 0 dots)."]),
    dict(arff_name="SSLfinal_State", docx_order=8, heading_keyword="HTTPS (Hyper Text",
         meaning="HTTPS usage combined with certificate issuer trust and certificate age.",
         doc_notes=[
             "Prose: 'the minimum age of a reputable certificate is two years'; rule uses 'Age of Certificate >= 1 Years'.",
             "Trusted issuers named in prose: GeoTrust, GoDaddy, Network Solutions, Thawte, Comodo, Doster, VeriSign. Case 'https + trusted issuer + age < 1 year' falls into 'Otherwise -> Phishing'.",
             "The name 'SSLfinal_State' does not appear in the DOCX.",
         ]),
    dict(arff_name="Domain_registeration_length", docx_order=9, heading_keyword="Domain Registration Length",
         meaning="Time until the domain registration expires.",
         doc_notes=["ARFF name is misspelled ('registeration')."]),
    dict(arff_name="Favicon", docx_order=10, heading_keyword="Favicon",
         meaning="Whether the favicon is loaded from a domain other than the one in the address bar.",
         doc_notes=[]),
    dict(arff_name="port", docx_order=11, heading_keyword="Port",
         meaning="Status (open/closed) of common ports on the server vs. their preferred status (DOCX table 'Common ports to be checked').",
         doc_notes=[
             "Rule reads 'Port # is of the Preffered Status -> Phishing; Otherwise -> Legitimate', which appears inverted relative to the prose (open, unneeded ports threaten users). Possible documentation error; not resolvable from the DOCX.",
             "Prose refers to 'Table 2' but the only port table is captioned 'Table 1'. How many/which ports must deviate is not specified.",
         ]),
    dict(arff_name="HTTPS_token", docx_order=12, heading_keyword="Token",
         meaning="Whether an 'HTTPS'/'HTTP' token appears in the domain part of the URL (e.g. https-www-paypal-...).",
         doc_notes=["Heading says 'HTTPS' token; rule says 'Using HTTP Token in Domain Part'."]),
    dict(arff_name="Request_URL", docx_order=13, heading_keyword="Request URL",
         meaning="Percentage of embedded objects (images, videos, sounds) loaded from another domain.",
         doc_notes=[
             "Rule has 3 outcomes (<22% / 22%-61% / otherwise) but the ARFF declares and contains only 2 codes {-1, 1}. How the 3 outcomes were collapsed is not documented.",
             "Rule text '%of Request URL>=22% and 61%' is missing the '<=' before 61%.",
         ]),
    dict(arff_name="URL_of_Anchor", docx_order=14, heading_keyword="Anchor",
         meaning="Percentage of <a> anchors pointing to a different domain or to no page ('#', '#content', '#skip', 'JavaScript ::void(0)').",
         doc_notes=[]),
    dict(arff_name="Links_in_tags", docx_order=15, heading_keyword="<Meta>",
         meaning="Percentage of links in <Meta>, <Script> and <Link> tags (implicitly: pointing to another domain).",
         doc_notes=["Rule gives '% of Links in <Meta>, <Script> and <Link>' without stating 'different domain'; only the prose implies it."]),
    dict(arff_name="SFH", docx_order=16, heading_keyword="Server Form Handler",
         meaning="Server Form Handler: empty / 'about:blank', or refers to an external domain.",
         doc_notes=[]),
    dict(arff_name="Submitting_to_email", docx_order=17, heading_keyword="Email",
         meaning="Whether form data is submitted to e-mail ('mail()' or 'mailto:').",
         doc_notes=[]),
    dict(arff_name="Abnormal_URL", docx_order=18, heading_keyword="Abnormal URL",
         meaning="Whether the host name (identity from WHOIS) is included in the URL.",
         doc_notes=["Exact comparison procedure between WHOIS identity and URL is not specified."]),
    dict(arff_name="Redirect", docx_order=19, heading_keyword="Forwarding",
         meaning="Number of times the website is redirected (forwarded).",
         doc_notes=[
             "Rule has 3 outcomes (<=1 / >=2 and <4 / otherwise) but the ARFF declares and contains only codes {0, 1}. It is the only feature without code -1; the mapping of 0/1 to the outcomes is not documented.",
             "ARFF name 'Redirect' vs DOCX heading 'Website Forwarding'.",
         ]),
    dict(arff_name="on_mouseover", docx_order=20, heading_keyword="Status Bar",
         meaning="Whether an onMouseOver event changes the status bar (fake URL display).",
         doc_notes=[]),
    dict(arff_name="RightClick", docx_order=21, heading_keyword="Right Click",
         meaning="Whether right click is disabled via JavaScript ('event.button==2').",
         doc_notes=["Prose says it is 'treated exactly as \"Using onMouseOver to hide the Link\"' - no section with that title exists (the section is 'Status Bar Customization')."]),
    dict(arff_name="popUpWidnow", docx_order=22, heading_keyword="Pop-up",
         meaning="Whether a pop-up window contains text fields.",
         doc_notes=["ARFF name is misspelled ('Widnow')."]),
    dict(arff_name="Iframe", docx_order=23, heading_keyword="IFrame",
         meaning="Whether an (invisible) iframe is used.",
         doc_notes=["Prose is about invisible iframes (frameBorder), but the rule says 'Using iframe -> Phishing' (any iframe)."]),
    dict(arff_name="age_of_domain", docx_order=24, heading_keyword="Age of Domain",
         meaning="Domain age from WHOIS (threshold 6 months).",
         doc_notes=[]),
    dict(arff_name="DNSRecord", docx_order=25, heading_keyword="DNS Record",
         meaning="Whether a DNS record exists for the domain.",
         doc_notes=[]),
    dict(arff_name="web_traffic", docx_order=26, heading_keyword="Traffic",
         meaning="Alexa traffic rank of the website (threshold 100,000; not ranked / no traffic).",
         doc_notes=[
             "Rule: rank < 100,000 -> Legitimate; rank > 100,000 -> Suspicious; otherwise -> 'Phish'. Rank exactly 100,000 is not covered; 'otherwise' is understood from prose as 'no traffic / not recognized by Alexa'.",
             "Depends on an external service (Alexa) at collection time; cannot be recomputed today from the DOCX alone.",
         ]),
    dict(arff_name="Page_Rank", docx_order=27, heading_keyword="PageRank",
         meaning="Google PageRank value (prose: range 0-1), threshold 0.2.",
         doc_notes=["Prose: 'about 95% of phishing webpages have no PageRank'; how 'no PageRank' is encoded is not stated (presumably < 0.2)."]),
    dict(arff_name="Google_Index", docx_order=28, heading_keyword="Google Index",
         meaning="Whether the webpage is indexed by Google.",
         doc_notes=[]),
    dict(arff_name="Links_pointing_to_page", docx_order=29, heading_keyword="Links Pointing",
         meaning="Number of links pointing to the webpage (thresholds 0 and 2).",
         doc_notes=["Prose: 'legitimate websites have at least 2 external links pointing to them', but the rule maps '>0 and <=2' to Suspicious (so exactly 2 links -> Suspicious). Whether only external links count is ambiguous ('even if some links are of the same domain')."]),
    dict(arff_name="Statistical_report", docx_order=30, heading_keyword="Statistical",
         meaning="Whether the host is in PhishTank 'Top 10 Domains'/'Top 10 IPs' (Jan 2010 - Nov 2012) or StopBadware 'Top 50' IPs.",
         doc_notes=["The UCI page states the dataset was 'collected mainly from: PhishTank archive, MillerSmiles archive, Google's searching operators'. This feature also uses PhishTank statistics -> possible overlap with the label source (to be reviewed, not confirmed)."]),
]

TARGET_NOTES = [
    "The DOCX does not describe the target attribute 'Result' at all (no section, no code meaning).",
    "The UCI dataset page (checked 2026-12-02) also does not define 'Result' or the meaning of -1 / 1.",
    "ARFF declares Result as nominal {-1, 1}; only these two codes occur (binary classification).",
]

FEATURE_NAMES = [f["arff_name"] for f in FEATURES]
