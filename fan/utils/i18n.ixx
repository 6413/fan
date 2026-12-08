module;

export module fan.i18n;

import std;

// Translations: one string table per language, keyed by the English text (the way gettext uses msgid), so the
// English source text is the key and the fallback at once: a key a table doesn't have shows in English.
//
//   gui::button(fan::tr("Save"));
//   gui::text(fan::trf("Connected to {}", where));   // placeholders let a language put the words in its own order
//
// A key may carry an ImGui id after "##" or "###": only the text before it is looked up, the id stays as it is, so
// "Settings###settings_window" keeps one window id in every language.
//
// Tables are added once (fan adds its own, an app adds its own for the same language codes) and the language can be
// changed at any time; tr() is lock free for keys without an id.

export namespace fan::i18n {

  struct entry_t {
    const char* key;
    const char* value;
  };

  struct language_t {
    const char* code;
    const char* name;   // in the language itself, the way a language list shows it
  };

  inline constexpr language_t languages[] = {
    {"en", "English"},
    {"zh_CN", "\xe7\xae\x80\xe4\xbd\x93\xe4\xb8\xad\xe6\x96\x87"},   // 简体中文
    {"fi", "Suomi"},
  };

  // adds entries to a language's table, at startup: before tr() is used on another thread
  void add_table(std::string_view code, std::span<const entry_t> entries);
  // an unknown code or "" is English
  void set_language(std::string_view code);
  std::string_view language();
  // counts language changes: something that caches translated text redoes it when this moves
  std::uint64_t generation();
  // every translated string of the current language, for building the glyphs a font needs
  std::string all_text();

  const char* tr(const char* key);
}

export namespace fan {
  inline const char* tr(const char* key) {
    return i18n::tr(key);
  }
  // a copy: the key itself comes back when there's no translation, and a temporary key would be gone
  inline std::string tr(const std::string& key) {
    return i18n::tr(key.c_str());
  }

  // tr() with std::format placeholders. A translation that doesn't format (a wrong placeholder) falls back to English
  template <typename... args_t>
  std::string trf(const char* fmt, args_t&&... args) {
    const char* translated = i18n::tr(fmt);
    try {
      return std::vformat(std::string_view(translated), std::make_format_args(args...));
    }
    catch (const std::format_error&) {
      if (translated == fmt) {
        return fmt;
      }
      try {
        return std::vformat(std::string_view(fmt), std::make_format_args(args...));
      }
      catch (const std::format_error&) {
        return fmt;
      }
    }
  }
}

// fan's own widgets, one table per language
#include "i18n/zh_CN.h"
#include "i18n/fi.h"

namespace fan::i18n {

  struct table_t {
    std::unordered_map<std::string_view, const char*> entries;
  };

  struct state_t {
    std::mutex mutex;
    std::unordered_map<std::string, std::unique_ptr<table_t>> tables;
    // texts with an id after "##": the translated text joined with the id, by language and key. Never freed: a
    // pointer tr() returned stays good after a language change
    std::unordered_map<std::string, std::unique_ptr<std::string>> joined;
    std::string code = "en";
    std::atomic<table_t*> active = nullptr;
    std::atomic<std::uint64_t> generation = 0;
  };

  void add_entries(state_t& s, std::string_view code, std::span<const entry_t> entries);

  state_t& state() {
    static state_t s;
    static bool fan_tables = [] {
      add_entries(s, "zh_CN", fan_strings_zh_CN);
      add_entries(s, "fi", fan_strings_fi);
      return true;
    }();
    (void)fan_tables;
    return s;
  }

  void add_entries(state_t& s, std::string_view code, std::span<const entry_t> entries) {
    auto& table = s.tables[std::string(code)];
    if (!table) {
      table = std::make_unique<table_t>();
    }
    for (const auto& entry : entries) {
      if (entry.key && entry.value && entry.value[0]) {
        table->entries[entry.key] = entry.value;
      }
    }
    if (s.code == code) {
      s.active.store(table.get(), std::memory_order_release);
      s.generation.fetch_add(1, std::memory_order_relaxed);
    }
  }

  void add_table(std::string_view code, std::span<const entry_t> entries) {
    auto& s = state();
    std::lock_guard lock(s.mutex);
    add_entries(s, code, entries);
  }

  void set_language(std::string_view code) {
    auto& s = state();
    std::lock_guard lock(s.mutex);
    bool known = false;
    for (const auto& l : languages) {
      known |= code == l.code;
    }
    std::string next = known ? std::string(code) : std::string("en");
    if (next == s.code) {
      return;
    }
    s.code = next;
    auto found = s.tables.find(next);
    // English has no table: every key is its own text. Tables are never freed, a tr() on another thread may still
    // read the one it found
    s.active.store(next == "en" || found == s.tables.end() ? nullptr : found->second.get(), std::memory_order_release);
    s.generation.fetch_add(1, std::memory_order_relaxed);
  }

  std::string_view language() {
    auto& s = state();
    std::lock_guard lock(s.mutex);
    // codes are the literals in languages[], the view outlives the lock
    for (const auto& l : languages) {
      if (s.code == l.code) {
        return l.code;
      }
    }
    return "en";
  }

  std::uint64_t generation() {
    return state().generation.load(std::memory_order_relaxed);
  }

  std::string all_text() {
    auto& s = state();
    std::lock_guard lock(s.mutex);
    std::string out;
    if (table_t* table = s.active.load(std::memory_order_acquire)) {
      for (const auto& [key, value] : table->entries) {
        out += value;
      }
    }
    return out;
  }

  const char* tr(const char* key) {
    if (!key || !key[0]) {
      return key;
    }
    auto& s = state();
    table_t* table = s.active.load(std::memory_order_acquire);
    if (!table) {
      return key;
    }
    std::string_view whole(key);
    std::size_t id_at = whole.find("##");
    if (id_at == std::string_view::npos) {
      auto found = table->entries.find(whole);
      return found == table->entries.end() ? key : found->second;
    }
    if (id_at == 0) {
      return key;   // only an id, nothing shown
    }
    auto found = table->entries.find(whole.substr(0, id_at));
    if (found == table->entries.end()) {
      return key;
    }
    std::lock_guard lock(s.mutex);
    auto& joined = s.joined[s.code + '' + std::string(whole)];
    if (!joined) {
      joined = std::make_unique<std::string>(std::string(found->second) + std::string(whole.substr(id_at)));
    }
    return joined->c_str();
  }
}
