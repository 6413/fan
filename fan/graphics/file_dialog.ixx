module;

export module fan.file_dialog;

import std;

import fan.event.types;
import fan.event;

export namespace fan::graphics {

  using file_cb_t      = std::function<void(std::string_view)>;
  using files_cb_t     = std::function<void(std::vector<std::string_view>)>;
  using dismissed_cb_t = std::function<void()>;

  struct dialog_t;

  dialog_t& open_file  (std::string_view filter, file_cb_t  on_done, dismissed_cb_t on_dismissed = {});
  dialog_t& open_files (std::string_view filter, files_cb_t on_done, dismissed_cb_t on_dismissed = {});
  dialog_t& save_file  (std::string_view filter, file_cb_t  on_done, dismissed_cb_t on_dismissed = {});
  dialog_t& open_folder(                         file_cb_t  on_done, dismissed_cb_t on_dismissed = {});
  // the save dialog with a file name filled in, opened in folder (empty: the usual place)
  dialog_t& save_file_named(std::string_view filter, std::string_view name, std::string_view folder, file_cb_t on_done, dismissed_cb_t on_dismissed = {});

  fan::event::waitv_t<std::optional<std::string>> co_open_file  (std::string_view filter);
  fan::event::waitv_t<std::vector<std::string>>   co_open_files (std::string_view filter);
  fan::event::waitv_t<std::optional<std::string>> co_save_file  (std::string_view filter);
  fan::event::waitv_t<std::optional<std::string>> co_open_folder();
}