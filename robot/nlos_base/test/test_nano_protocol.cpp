// Unit tests of the Nano line protocol (nano_protocol.hpp): parsing of "e" lines, the boot banner,
// counter wrap-around and formatting / clamping of "v" commands. Built by CMakeLists.txt with ament_cmake_gtest.
#include <gtest/gtest.h>

#include <limits>

#include "nlos_base/nano_protocol.hpp"

using nlos_base::count_delta;
using nlos_base::format_velocity_command;
using nlos_base::parse_encoder_line;

TEST(NanoProtocol, ParsesEncoderLine)
{
  const auto s = parse_encoder_line("e -12 345 67890");
  ASSERT_TRUE(s);
  EXPECT_EQ(s->left, -12);
  EXPECT_EQ(s->right, 345);
  EXPECT_EQ(s->stamp_ms, 67890u);
}

TEST(NanoProtocol, AcceptsCarriageReturnAndExtremes)
{
  const auto s = parse_encoder_line("e -2147483648 2147483647 4294967295\r");
  ASSERT_TRUE(s);
  EXPECT_EQ(s->left, std::numeric_limits<int32_t>::min());
  EXPECT_EQ(s->right, std::numeric_limits<int32_t>::max());
  EXPECT_EQ(s->stamp_ms, 4294967295u);
}

TEST(NanoProtocol, RejectsMalformedLines)
{
  EXPECT_FALSE(parse_encoder_line(""));
  EXPECT_FALSE(parse_encoder_line("# READY NANO JETSON DRIVE v1"));
  EXPECT_FALSE(parse_encoder_line("e 1 2"));
  EXPECT_FALSE(parse_encoder_line("e 1 2 3 4"));
  EXPECT_FALSE(parse_encoder_line("e1 2 3"));
  EXPECT_FALSE(parse_encoder_line("e 1 x 3"));
  EXPECT_FALSE(parse_encoder_line("e 1 2 -3"));
}

TEST(NanoProtocol, ReadyLine)
{
  EXPECT_TRUE(nlos_base::is_ready_line("# READY NANO JETSON DRIVE v1"));
  EXPECT_FALSE(nlos_base::is_ready_line("e 0 0 0"));
}

TEST(NanoProtocol, CountDeltaWrapsAround)
{
  EXPECT_EQ(count_delta(5, 2), 3);
  EXPECT_EQ(count_delta(-3, 2), -5);
  EXPECT_EQ(count_delta(std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()),
    1);
  EXPECT_EQ(count_delta(std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::min()),
    -1);
  EXPECT_EQ(nlos_base::stamp_delta(3u, 4294967290u), 9u);
}

TEST(NanoProtocol, FormatsAndClampsCommand)
{
  EXPECT_EQ(format_velocity_command(120, -45, 1800), "v 120 -45\n");
  EXPECT_EQ(format_velocity_command(5000, -5000, 1800), "v 1800 -1800\n");
}
