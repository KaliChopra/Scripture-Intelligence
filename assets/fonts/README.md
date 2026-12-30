# Fonts

Bundled: static, Latin-subset builds of **Noto Serif** and static builds of **Noto Serif Devanagari**, under the SIL Open Font License 1.1 (texts alongside).

## Using Mangal, Kokila or Samyak

These are not bundled. Mangal and Kokila are Microsoft fonts; check the licence of any Samyak copy you download.

| System | What to do |
|---|---|
| Windows | Mangal and Kokila: Settings > System > Optional features > add **Devanagari Supplemental Fonts**. Samyak: right-click the `.ttf` file > Install. |
| macOS | Open the `.ttf` file and choose Install in Font Book. |
| Linux | Copy the `.ttf` file to `~/.local/share/fonts` and run `fc-cache -f`. Some distributions package Samyak, e.g. `fonts-samyak-deva` on Debian and Ubuntu. |

You can also drop `.ttf` files into this folder; git ignores them.

- **PDF:** the font is embedded. If the chosen font is missing, the bundled Noto font is used and a warning names the replacement.
- **Word:** only the font's name is stored, so it must be installed wherever the file is opened. Otherwise Word picks another Devanagari font.
