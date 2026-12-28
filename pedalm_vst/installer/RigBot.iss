; =============================================================================
; RigBot Windows x64 Installer (Inno Setup 6)
; Ships BOTH:
;   - RigBot VST3 Plugin  ({autocf}\VST3\RigBot.vst3)
;   - RigBot Standalone   ({app}\RigBot.exe — ASIO / WASAPI / DirectSound)
; Deduplicates the ~2.3 GB Resources/ payload ONCE inside the installer and on
; disk via `resources_root.txt`, saving ~2.3 GB on every machine!
; =============================================================================

#ifndef MyAppVersion
  #define MyAppVersion "0.1.0-alpha.1"
#endif
#ifndef MyAppNumericVersion
  #define MyAppNumericVersion "0.1.0.0"
#endif
#ifndef StageDir
  #define StageDir "..\..\pedalm_vst\dist"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\release\v0.1.0-alpha.1"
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
Name: "full"; Description: "Full Installation (VST3 Plugin + Standalone App)"
Name: "vst3only"; Description: "VST3 Plugin Only (for DAWs: Cubase, Reaper, FL Studio, Ableton)"
Name: "standaloneonly"; Description: "Standalone Desktop App Only (ASIO / WASAPI)"
Name: "custom"; Description: "Custom Installation"; Flags: iscustom

[Components]
Name: "core"; Description: "RigBot AI Tone Engine, Weights & 85 Built-in LV2 Modules (Required)"; Types: full vst3only standaloneonly custom; Flags: fixed
Name: "vst3"; Description: "RigBot VST3 Plugin (64-bit)"; Types: full vst3only
Name: "standalone"; Description: "RigBot Standalone Application (ASIO / WASAPI)"; Types: full standaloneonly

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut for RigBot Standalone"; GroupDescription: "Additional shortcuts:"; Components: standalone

[Files]
; 1) Shared Zero-Python Engine, 85 LV2 Bundles, Psycho-Card v3.2, Factory Presets & GGUF Weights (embedded ONCE!)
Source: "{#StageDir}\RigBot_Standalone\Resources\*"; DestDir: "{app}\Resources"; Components: core; Flags: ignoreversion recursesubdirs createallsubdirs

; 2) Standalone Executable (ASIO / WASAPI / DirectSound)
Source: "{#StageDir}\RigBot_Standalone\RigBot.exe"; DestDir: "{app}"; Components: standalone; Flags: ignoreversion

; 3) VST3 Plugin Binary + Manifest (points to shared {app}\Resources via resources_root.txt written in [Code])
Source: "{#StageDir}\RigBot.vst3\Contents\x86_64-win\RigBot.vst3"; DestDir: "{autocf}\VST3\RigBot.vst3\Contents\x86_64-win"; Components: vst3; Flags: ignoreversion
Source: "{#StageDir}\RigBot.vst3\Contents\Resources\moduleinfo.json"; DestDir: "{autocf}\VST3\RigBot.vst3\Contents\Resources"; Components: vst3; Flags: ignoreversion skipifsourcedoesntexist
Source: "{#StageDir}\RigBot.vst3\desktop.ini"; DestDir: "{autocf}\VST3\RigBot.vst3"; Components: vst3; Flags: ignoreversion skipifsourcedoesntexist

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
procedure CurStepChanged(CurStep: TSetupStep);
var
  VstResDir: String;
  PtrFile: String;
  SharedResDir: String;
begin
  if (CurStep = ssPostInstall) and WizardIsComponentSelected('vst3') then
  begin
    VstResDir := ExpandConstant('{autocf}\VST3\RigBot.vst3\Contents\Resources');
    ForceDirectories(VstResDir);
    PtrFile := VstResDir + '\resources_root.txt';
    SharedResDir := ExpandConstant('{app}\Resources');
    SaveStringToFile(PtrFile, SharedResDir, False);
  end;
end;
