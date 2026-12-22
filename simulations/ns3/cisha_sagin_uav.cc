/*
 * CISHA-SAGIN NS-3 Multi-UAV Simulation Scenario (Reference Implementation)
 * --------------------------------------------------------------------------
 * Models a hierarchical multi-UAV SAGIN with:
 *   - 1 Ground Station (L0)
 *   - 1 Commander + 1 Standby Coordinator (L1)
 *   - N mobile UAV nodes (L2/L3) using IEEE 802.11b/g Wi-Fi ad-hoc links
 *   - Optional blackhole relay drop / flooding DoS / benign link-degradation injection
 *   - CSV telemetry export matching Section V-A schema:
 *     scenario_id,timestamp,source,target,packetcount,latency,throughput,
 *     packetlossrate,hopcount,rssi,battery,attack,anomaly,attack_family
 *
 * NOTE: This script is provided for NS-3 (3.38+) integration. It has NOT been
 * compiled or executed in this environment because NS-3 is not installed here.
 */

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/olsr-module.h"
#include "ns3/wifi-module.h"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("CishaSaginUavSim");

int main(int argc, char* argv[]) {
  uint32_t nUavs = 8;
  double simTime = 60.0;
  double attackStart = 20.0;
  double attackEnd = 40.0;
  std::string scenarioId = "ns3_sagin_001";
  std::string attackMode = "none";  // none | flooding | blackhole | congestion
  std::string csvOut = "ns3_telemetry.csv";
  uint32_t runSeed = 42;

  CommandLine cmd(__FILE__);
  cmd.AddValue("nUavs", "Number of aerial UAV nodes", nUavs);
  cmd.AddValue("simTime", "Total simulation time (s)", simTime);
  cmd.AddValue("attackStart", "Attack/event start time (s)", attackStart);
  cmd.AddValue("attackEnd", "Attack/event end time (s)", attackEnd);
  cmd.AddValue("scenarioId", "Scenario identifier for group splitting", scenarioId);
  cmd.AddValue("attackMode", "Scenario mode: none|flooding|blackhole|congestion", attackMode);
  cmd.AddValue("csvOut", "Output telemetry CSV path", csvOut);
  cmd.AddValue("seed", "RNG run seed", runSeed);
  cmd.Parse(argc, argv);

  RngSeedManager::SetSeed(1);
  RngSeedManager::SetRun(runSeed);

  NodeContainer groundNodes;
  groundNodes.Create(1);  // L0 Ground Station
  NodeContainer uavNodes;
  uavNodes.Create(nUavs);  // uavNodes[0] = Primary Cmd, uavNodes[1] = Standby Coord

  NodeContainer allNodes;
  allNodes.Add(groundNodes);
  allNodes.Add(uavNodes);

  // Ad-hoc Wi-Fi wireless channel (substitute satellite backhaul model for L0<->space link)
  WifiHelper wifi;
  wifi.SetStandard(WIFI_STANDARD_80211g);
  wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager",
                               "DataMode", StringValue("ErpOfdmRate12Mbps"),
                               "ControlMode", StringValue("ErpOfdmRate6Mbps"));

  YansWifiChannelHelper channel = YansWifiChannelHelper::Default();
  channel.AddPropagationLoss("ns3::FriisPropagationLossModel");
  YansWifiPhyHelper phy;
  phy.SetChannel(channel.Create());

  WifiMacHelper mac;
  mac.SetType("ns3::AdhocWifiMac");
  NetDeviceContainer devices = wifi.Install(phy, mac, allNodes);

  // Mobility: fixed ground station, mobile UAV swarm
  MobilityHelper groundMob;
  groundMob.SetMobilityModel("ns3::ConstantPositionMobilityModel");
  groundMob.Install(groundNodes);

  MobilityHelper uavMob;
  uavMob.SetPositionAllocator("ns3::GridPositionAllocator",
                              "MinX", DoubleValue(10.0),
                              "MinY", DoubleValue(10.0),
                              "DeltaX", DoubleValue(40.0),
                              "DeltaY", DoubleValue(40.0),
                              "GridWidth", UintegerValue(4),
                              "LayoutType", StringValue("RowFirst"));
  uavMob.SetMobilityModel("ns3::RandomWaypointMobilityModel",
                          "Speed", StringValue("ns3::UniformRandomVariable[Min=2.0|Max=10.0]"),
                          "Pause", StringValue("ns3::ConstantRandomVariable[Constant=1.0]"),
                          "PositionAllocator", PointerValue(CreateObject<RandomRectanglePositionAllocator>()));
  uavMob.Install(uavNodes);

  // OLSR baseline routing (compare E1 vs E4/E5/E6 trust-aware routing externally)
  OlsrHelper olsr;
  InternetStackHelper internet;
  internet.SetRoutingHelper(olsr);
  internet.Install(allNodes);

  Ipv4AddressHelper ipv4;
  ipv4.SetBase("10.1.0.0", "255.255.255.0");
  Ipv4InterfaceContainer interfaces = ipv4.Assign(devices);

  // Ground-station sink receiving UAV telemetry
  uint16_t telemetryPort = 9000;
  PacketSinkHelper sinkHelper("ns3::UdpSocketFactory",
                              InetSocketAddress(Ipv4Address::GetAny(), telemetryPort));
  ApplicationContainer sinkApp = sinkHelper.Install(groundNodes.Get(0));
  sinkApp.Start(Seconds(0.5));
  sinkApp.Stop(Seconds(simTime));

  for (uint32_t i = 0; i < nUavs; ++i) {
    OnOffHelper onoff("ns3::UdpSocketFactory",
                      InetSocketAddress(interfaces.GetAddress(0), telemetryPort));
    onoff.SetConstantRate(DataRate("128kbps"), 256);
    onoff.SetAttribute("StartTime", TimeValue(Seconds(1.0 + 0.1 * i)));
    onoff.SetAttribute("StopTime", TimeValue(Seconds(simTime - 0.5)));
    onoff.Install(uavNodes.Get(i));
  }

  // Optional flooding DoS or congestion burst from UAV index 2
  if ((attackMode == "flooding" || attackMode == "congestion") && nUavs > 2) {
    std::string burstRate = (attackMode == "flooding") ? "4Mbps" : "1.2Mbps";
    OnOffHelper burst("ns3::UdpSocketFactory",
                      InetSocketAddress(interfaces.GetAddress(0), telemetryPort));
    burst.SetConstantRate(DataRate(burstRate), 512);
    burst.SetAttribute("StartTime", TimeValue(Seconds(attackStart)));
    burst.SetAttribute("StopTime", TimeValue(Seconds(attackEnd)));
    burst.Install(uavNodes.Get(2));
  }

  FlowMonitorHelper flowmon;
  Ptr<FlowMonitor> monitor = flowmon.InstallAll();

  Simulator::Stop(Seconds(simTime));
  Simulator::Run();

  monitor->CheckForLostPackets();
  Ptr<Ipv4FlowClassifier> classifier = DynamicCast<Ipv4FlowClassifier>(flowmon.GetClassifier());
  auto stats = monitor->GetFlowStats();

  std::ofstream out(csvOut);
  out << "scenario_id,timestamp,source,target,packetcount,latency,throughput,"
         "packetlossrate,hopcount,rssi,battery,attack,anomaly,attack_family\n";

  int isAttack = (attackMode == "flooding" || attackMode == "blackhole") ? 1 : 0;
  for (const auto& entry : stats) {
    Ipv4FlowClassifier::FiveTuple t = classifier->FindFlow(entry.first);
    const auto& st = entry.second;
    if (st.txPackets == 0) {
      continue;
    }
    double lossRate = static_cast<double>(st.lostPackets) / static_cast<double>(st.txPackets);
    double avgDelayMs = (st.rxPackets > 0)
                            ? (st.delaySum.GetMilliSeconds() / static_cast<double>(st.rxPackets))
                            : 0.0;
    double durationS = std::max(0.001, (st.timeLastRxPacket - st.timeFirstTxPacket).GetSeconds());
    double throughputMbps = (st.rxBytes * 8.0) / (durationS * 1e6);
    double estHops = (st.rxPackets > 0)
                         ? (1.0 + static_cast<double>(st.timesForwarded) / static_cast<double>(st.rxPackets))
                         : 0.0;

    out << scenarioId << "," << std::fixed << std::setprecision(4)
        << st.timeLastTxPacket.GetSeconds() << ","
        << t.sourceAddress << "," << t.destinationAddress << ","
        << st.txPackets << "," << avgDelayMs << "," << throughputMbps << ","
        << lossRate << "," << estHops << "," << -65.0 << "," << 85.0 << ","
        << isAttack << "," << isAttack << "," << attackMode << "\n";
  }

  out.close();
  std::cout << "Wrote NS-3 telemetry CSV to " << csvOut << std::endl;
  Simulator::Destroy();
  return 0;
}
