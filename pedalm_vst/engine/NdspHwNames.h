#pragma once

#include <string>
#include <unordered_map>

namespace pedalm::engine {

inline const std::unordered_map<std::string, std::string>& ndspToRealHw() {
    static const std::unordered_map<std::string, std::string> kMap = {
        // 1. Soldano SLO-100 X (8 + 3 global = 11)
        { "NdspSloComp", "SoldanoOptoComp" },
        { "NdspSloOD1", "BossSD1Drive" },
        { "NdspSloOD2", "FulltoneOCD" },
        { "NdspSloChorus", "BBD80sChorus" },
        { "NdspSlo100", "SoldanoSLO100" },
        { "NdspSloCab412", "CabSoldano412" },
        { "NdspSloDelay", "PingPongDigiDelay" },
        { "NdspSloReverb", "SoldanoHallVerb" },
        { "NdspGate", "AdaptiveNoiseGate" },
        { "NdspTranspose", "PolyDropTranspose" },
        { "NdspDoubler", "ADTStereoDoubler" },

        // 2. Archetype Cory Wong X (14)
        { "NdspCwWah", "FunkAutoWah" },
        { "NdspCwPostal", "MuTronEnvelope" },
        { "NdspCw4thComp", "WamplerEgoComp" },
        { "NdspCwTuber", "IbanezTS808" },
        { "NdspCwBigRig", "OptimistOverdrive" },
        { "NdspCwDiFunk", "NeveConsoleDI" },
        { "NdspCwCleanMachine", "TwinJCClean" },
        { "NdspCwAmpSnob", "DumbleODS" },
        { "NdspCwCabFunk", "CabFunkConsole" },
        { "NdspCwCabClean", "CabTwinOpen212" },
        { "NdspCwCabSnob", "CabDumbleODS" },
        { "NdspCw80sChorus", "DimensionDChorus" },
        { "NdspCwDelayYY", "VintageDualDelay" },
        { "NdspCwWashVerb", "ShimmerWashVerb" },

        // 3. Archetype John Mayer X (17)
        { "NdspJmKatana", "KeeleyKatanaBoost" },
        { "NdspJmQTron", "EHXQTronFilter" },
        { "NdspJmCentaur", "KlonCentaur" },
        { "NdspJmTealbreaker", "TS10Bluesbreaker" },
        { "NdspJmAquaPuss", "WayHugeAquaPuss" },
        { "NdspJmSpringVerb", "TubeSpringTank" },
        { "NdspJmHarmTrem", "BrownfaceHarmTrem" },
        { "NdspJmVibroverb", "FenderVibroverb64" },
        { "NdspJmDumbleSSS", "DumbleSSS002" },
        { "NdspJmTwoRock83", "TwoRockSig83" },
        { "NdspJmThreeInOne", "TrioTripleHead" },
        { "NdspJmCabVibro", "CabVibroverb115" },
        { "NdspJmCabDumble", "CabDumbleSSS" },
        { "NdspJmCabTwoRock", "CabTwoRock212" },
        { "NdspJmStudioComp", "PostAmpOptoComp" },
        { "NdspJmDreamDelay", "StudioDreamDelay" },
        { "NdspJmStudioVerb", "StudioPlateHall" },

        // 4. Archetype Mateus Asato (12)
        { "NdspMaComp", "DiamondTiltComp" },
        { "NdspMaOD1", "JanRayProteinOD" },
        { "NdspMaOD2", "DRV1981Rat" },
        { "NdspMaMod", "FlintWaterfallMod" },
        { "NdspMaMatchless", "MatchlessDC30" },
        { "NdspMaLoneStar", "MesaLoneStar" },
        { "NdspMaShivaLead", "BognerShivaLead" },
        { "NdspMaCabMatchless", "CabMatchless212" },
        { "NdspMaCabLoneStar", "CabLoneStar212" },
        { "NdspMaCabShiva", "CabBognerShiva412" },
        { "NdspMaTapeEcho", "RolandRE201Echo" },
        { "NdspMaRackVerb", "BoutiqueRackVerb" },

        // 5. Archetype Misha Mansoor X (16)
        { "NdspMmLaser", "LaserRingPitch" },
        { "NdspMmGlitch", "GranularGlitchFX" },
        { "NdspMmHorizonComp", "HorizonFETComp" },
        { "NdspMmTapeEcho", "PreAmpTapeEcho" },
        { "NdspMmDualOctaver", "DualSubUpOctaver" },
        { "NdspMmPrecisionDrive", "HorizonPrecisionDrive" },
        { "NdspMmChaosHM2", "BossHM2Chainsaw" },
        { "NdspMmClean", "AmericanCleanHead" },
        { "NdspMmRhythm", "PeaveyInvective" },
        { "NdspMmLead", "FriedmanBritLead" },
        { "NdspMmCabClean", "CabModernClean" },
        { "NdspMmCabRhythm", "CabDjentMetal412" },
        { "NdspMmCabLead", "CabBritLead412" },
        { "NdspMmModulator", "TCSCFChorusFlanger" },
        { "NdspMmStereoDelay", "TC2290StereoDelay" },
        { "NdspMmReverb", "LoFiShimmerVerb" },

        // 6. Archetype Nolly X (15)
        { "NdspNollyComp", "SolidStateComp" },
        { "NdspNollyOD1", "MaxonOD808" },
        { "NdspNollyPreDelay", "PreAmpStompDelay" },
        { "NdspNollyOD2", "TimmyOverdrive" },
        { "NdspNollyShivaClean", "BognerShivaClean" },
        { "NdspNollyJCM800", "MarshallJCM800" },
        { "NdspNolly5150", "Peavey5150Block" },
        { "NdspNollyVictoryLead", "VictoryV30Lead" },
        { "NdspNollyCabClean", "CabBognerClean" },
        { "NdspNollyCabCrunch", "CabMarshall412" },
        { "NdspNollyCabRhythm", "CabPeavey5150V30" },
        { "NdspNollyCabLead", "CabVictoryV30" },
        { "NdspNollyPostDelay", "ModPingPongDelay" },
        { "NdspNollyReverb", "AmbientStudioVerb" },
        { "NdspGraphicEQ9", "GraphicEQ9Band" },

        // 7. Archetype Petrucci X (15)
        { "NdspJpWah", "DunlopJP95Wah" },
        { "NdspJpComp", "RackSolidComp" },
        { "NdspJpOD", "MesaGridSlammer" },
        { "NdspJpPhaser", "UniVibePhaser" },
        { "NdspJpPreChorus", "DreamscapeChorus" },
        { "NdspJpFlanger", "AnalogJetFlanger" },
        { "NdspJpPiezo", "PiezoAcousticPre" },
        { "NdspJp2cClean", "MesaJP2CClean" },
        { "NdspJp2cRhythm", "MesaJP2CRhythm" },
        { "NdspJp2cLead", "MesaJP2CLead" },
        { "NdspJpCab412", "CabMesaRecto412" },
        { "NdspJpRackChorus", "TC1210RackChorus" },
        { "NdspJpRackDelay", "CrystalRackDelay" },
        { "NdspJpRackReverb", "StudioRackVerb" },
        { "NdspParametricEQ4", "ParametricEQ4Band" },

        // 8. Archetype Rabea X (13)
        { "NdspRabeaOverlord", "OverlordMonoSynth" },
        { "NdspRabeaTwinBlade", "SlideRIGDualComp" },
        { "NdspRabeaChaosBed", "ChaosDualOctaver" },
        { "NdspRabeaColossus", "ColossusHeavyFuzz" },
        { "NdspRabeaParagon", "ParagonDualOD" },
        { "NdspRabeaClean", "FenderTwinCali" },
        { "NdspRabeaKrakenCrunch", "VictoryKrakenCrunch" },
        { "NdspRabeaKrakenLead", "VictoryKrakenLead" },
        { "NdspRabeaCabClean", "CabCaliClean" },
        { "NdspRabeaCabCrunch", "CabKrakenCrunch" },
        { "NdspRabeaCabLead", "CabKrakenLead412" },
        { "NdspRabeaAtlasDelay", "AtlasIciclesDelay" },
        { "NdspRabeaAeonsVerb", "AeonsFreezeVerb" },
    };
    return kMap;
}

inline std::string mapNdspToHw(const std::string& ndspName) {
    const auto& m = ndspToRealHw();
    auto it = m.find(ndspName);
    return it != m.end() ? it->second : ndspName;
}

} // namespace pedalm::engine
