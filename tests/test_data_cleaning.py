from bangla_diffusion.data_cleaning import basic_repair, clean_news, clean_nctb, strip_html


def test_news_cleaning_removes_byline_and_prompts():
    text = "নিজস্ব প্রতিবেদক\nশেয়ার করুন\nমূল সংবাদটি এখানে লেখা হয়েছে।\nhttps://example.com"
    cleaned = clean_news(text, headline="আজকের সংবাদ")
    assert "নিজস্ব প্রতিবেদক" not in cleaned
    assert "শেয়ার করুন" not in cleaned
    assert "https://" not in cleaned
    assert cleaned.startswith("আজকের সংবাদ")


def test_nctb_page_numbers_are_removed():
    cleaned = clean_nctb("পৃষ্ঠা ১২\nআলো একটি শক্তি।\n১৩\nউদাহরণটি সম্পূর্ণ।")
    assert "পৃষ্ঠা ১২" not in cleaned
    assert "আলো একটি শক্তি" in cleaned


def test_html_and_controls_are_repaired():
    assert strip_html("<p>বাংলা</p><script>bad</script>").strip() == "বাংলা"
    assert "\x00" not in basic_repair("বাংলা\x00 ভাষা")
