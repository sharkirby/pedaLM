; =============================================================================
; RigBot Windows x64 Installer (Inno Setup 6)
; Ships:
;   - RigBot VST3 Plugin  ({autocf}\VST3\RigBot.vst3)
;   - RigBot Standalone   ({app}\RigBot.exe — ASIO / WASAPI / DirectSound)
;   - Pluggable LV2 Gear Packs installed to user config dir ({userappdata}\PedaLM\lv2):
;       * Curated Essentials Pack (62 iconic gears incl. 19 classic amps, 7 cabs, Wah, Spring, Rotary, Graphic EQ — Recommended)
;       * Full MOD Desktop Pack   (All 158 Windows LV2 + AIDA-X Amp gears — 0 Linux-only gaps)
;       * None                    (Bring your own VST3 plugins via Add new gear)
; Deduplicates the ~2.3 GB Resources/ payload ONCE inside the installer and on
; disk via `resources_root.txt`, saving ~2.3 GB on every machine!
; =============================================================================

#ifndef MyAppVersion
  #define MyAppVersion "0.2.0-alpha.1"
#endif
#ifndef MyAppNumericVersion
  #define MyAppNumericVersion "0.2.0.0"
#endif
#ifndef StageDir
  #define StageDir "..\..\release\v0.2.0-alpha.1"
#endif
#ifndef Lv2PacksDir
  #define Lv2PacksDir "..\..\release\v0.2.0-alpha.1\_lv2_packs_stage"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\release\v0.2.0-alpha.1"
#endif
#ifndef RepoRoot
  #define RepoRoot "..\.."
#endif

#define MyAppName      "RigBot"
#define MyAppPublisher "RigBot Audio"
#define MyAppURL       "https://github.com/sharkirby/pedaLM"
#define MyAppExeName   "RigBot.exe"

[Setup]
AppId={{8F5E3B72-41C9-4D62-9A2E-9F6049A7B301}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
VersionInfoVersion={#MyAppNumericVersion}
VersionInfoTextVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
LicenseFile={#RepoRoot}\LICENSE
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir={#OutputDir}
OutputBaseFilename=RigBot-v{#MyAppVersion}-Windows-x64-Setup
Compression=lzma2/fast
LZMANumBlockThreads=8
SolidCompression=no
WizardStyle=modern
UninstallDisplayName={#MyAppName} {#MyAppVersion}
UninstallDisplayIcon={app}\{#MyAppExeName}
CloseApplications=force
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Types]
Name: "recommended"; Description: "Recommended (VST3 + Standalone + Curated Essentials — 62 Iconic Gears, 19 Classic Amps & 7 Cabs)"
Name: "fullmod"; Description: "Full MOD Library (VST3 + Standalone + All 158 MOD + Classic Amp & Cab Gears)"
Name: "vst3only"; Description: "VST3 Plugin Only + Curated Essentials (62 Gears)"
Name: "standaloneonly"; Description: "Standalone App Only + Curated Essentials (62 Gears)"
Name: "byog"; Description: "Bring Your Own Gear (No Built-in LV2 — Use Own VST3 Plugins)"
Name: "custom"; Description: "Custom Installation"; Flags: iscustom

[Components]
Name: "core"; Description: "RigBot AI Tone Engine & Model Weights (Required)"; Types: recommended fullmod vst3only standaloneonly byog custom; Flags: fixed
Name: "vst3"; Description: "RigBot VST3 Plugin (64-bit, for Cubase / Reaper / FL / Ableton)"; Types: recommended fullmod vst3only byog
Name: "standalone"; Description: "RigBot Standalone Desktop App (ASIO / WASAPI)"; Types: recommended fullmod standaloneonly byog
Name: "gearpack"; Description: "Pluggable LV2 Gear Library (Installed to %APPDATA%\PedaLM\lv2)"; Types: recommended fullmod vst3only standaloneonly byog custom; Flags: fixed
Name: "gearpack\curated"; Description: "Curated Essentials Pack — 62 Iconic Pedals, Classic Amps & 7 Cabinets (Recommended)"; Types: recommended vst3only standaloneonly; Flags: exclusive
Name: "gearpack\full"; Description: "Full MOD Desktop Pack — All 158 Built-in Effects, Amps & Cabinets"; Types: fullmod; Flags: exclusive
Name: "gearpack\none"; Description: "No Built-in LV2 Gear — Bring Your Own VST3 Plugins Only"; Types: byog; Flags: exclusive

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut for RigBot Standalone"; GroupDescription: "Additional shortcuts:"; Components: standalone

[Files]
; 1) Shared Zero-Python Engine, Psycho-Card v3.2, Hardware Catalog, Factory Presets & GGUF Weights (embedded ONCE, excluding portable lv2_seed!)
Source: "{#StageDir}\RigBot_Standalone\Resources\*"; DestDir: "{app}\Resources"; Excludes: "lv2_seed\*,lv2\*"; Components: core; Flags: ignoreversion recursesubdirs createallsubdirs

; 2) Standalone Executable (ASIO / WASAPI / DirectSound)
Source: "{#StageDir}\RigBot_Standalone\RigBot.exe"; DestDir: "{app}"; Components: standalone; Flags: ignoreversion

; 3) VST3 Plugin Binary + Manifest (points to shared {app}\Resources via resources_root.txt written in [Code])
Source: "{#StageDir}\RigBot.vst3\Contents\x86_64-win\RigBot.vst3"; DestDir: "{autocf}\VST3\RigBot.vst3\Contents\x86_64-win"; Components: vst3; Flags: ignoreversion
Source: "{#StageDir}\RigBot.vst3\Contents\Resources\moduleinfo.json"; DestDir: "{autocf}\VST3\RigBot.vst3\Contents\Resources"; Components: vst3; Flags: ignoreversion skipifsourcedoesntexist
Source: "{#StageDir}\RigBot.vst3\desktop.ini"; DestDir: "{autocf}\VST3\RigBot.vst3"; Components: vst3; Flags: ignoreversion skipifsourcedoesntexist

; 4) Pluggable LV2 Gear Packs -> {userappdata}\PedaLM\lv2 (right next to user configs!)
Source: "{#Lv2PacksDir}\curated\*"; DestDir: "{userappdata}\PedaLM\lv2"; Components: gearpack\curated gearpack\full; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#Lv2PacksDir}\extra\*"; DestDir: "{userappdata}\PedaLM\lv2"; Components: gearpack\full; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#Lv2PacksDir}\curated_bundles.txt"; DestDir: "{userappdata}\PedaLM"; DestName: "managed_lv2_bundles.txt"; Components: gearpack\curated; Flags: ignoreversion
Source: "{#Lv2PacksDir}\full_bundles.txt"; DestDir: "{userappdata}\PedaLM"; DestName: "managed_lv2_bundles.txt"; Components: gearpack\full; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Components: standalone
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Components: standalone; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName} Standalone"; Components: standalone; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: files; Name: "{autocf}\VST3\RigBot.vst3\Contents\Resources\resources_root.txt"
Type: filesandordirs; Name: "{autocf}\VST3\RigBot.vst3"

[Code]
procedure CleanPreviousManagedLv2Bundles();
var
  PedaLmDir: String;
  Lv2Dir: String;
  ListFile: String;
  Lines: TArrayOfString;
  I: Integer;
  BundleName: String;
  TargetDir: String;
begin
  PedaLmDir := ExpandConstant('{userappdata}\PedaLM');
  Lv2Dir := PedaLmDir + '\lv2';
  ListFile := PedaLmDir + '\managed_lv2_bundles.txt';
  if FileExists(ListFile) and DirExists(Lv2Dir) then
  begin
    if LoadStringsFromFile(ListFile, Lines) then
    begin
      for I := 0 to GetArrayLength(Lines) - 1 do
      begin
        BundleName := Trim(Lines[I]);
        if (BundleName <> '') and (Pos('\', BundleName) = 0) and (Pos('/', BundleName) = 0) then
        begin
          TargetDir := Lv2Dir + '\' + BundleName;
          if DirExists(TargetDir) then
            DelTree(TargetDir, True, True, True);
        end;
      end;
    end;
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  VstResDir: String;
  PtrFile: String;
  SharedResDir: String;
  PedaLmDir: String;
  PackName: String;
  MarkerJson: String;
  KvBin: String;
begin
  PedaLmDir := ExpandConstant('{userappdata}\PedaLM');

  if CurStep = ssInstall then
  begin
    // Remove previously installer-managed MOD bundles before writing newly selected pack
    // (preserves any custom third-party .lv2 folders manually placed by the user!).
    CleanPreviousManagedLv2Bundles();
  end;

  if CurStep = ssPostInstall then
  begin
    ForceDirectories(PedaLmDir);

    if WizardIsComponentSelected('vst3') then
    begin
      VstResDir := ExpandConstant('{autocf}\VST3\RigBot.vst3\Contents\Resources');
      ForceDirectories(VstResDir);
      PtrFile := VstResDir + '\resources_root.txt';
      SharedResDir := ExpandConstant('{app}\Resources');
      SaveStringToFile(PtrFile, SharedResDir, False);
    end;

    if WizardIsComponentSelected('gearpack\full') then
      PackName := 'full'
    else if WizardIsComponentSelected('gearpack\curated') then
      PackName := 'curated'
    else
    begin
      PackName := 'none';
      ForceDirectories(PedaLmDir + '\lv2');
      SaveStringToFile(PedaLmDir + '\managed_lv2_bundles.txt', '', False);
    end;

    MarkerJson := '{"pack":"' + PackName + '","version":"{#MyAppVersion}","installed_by":"setup"}' + #13#10;
    SaveStringToFile(PedaLmDir + '\installed_pack.json', MarkerJson, False);

    // Invalidate previous cached KV binary so RigBot cleanly builds KV-Cache matching the chosen pack
    KvBin := PedaLmDir + '\kv_cache\pedalm_user_pool_kv.bin';
    if FileExists(KvBin) then
      DeleteFile(KvBin);
  end;
end;
